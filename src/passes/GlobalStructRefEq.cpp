/*
 * Copyright 2026 WebAssembly Community Group participants
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

//
// Promotes `ref.eq` comparisons on immutable fields of closed-world global-only
// structs to compare the outer struct reference directly:
//
//   (ref.eq (struct.get $S $f <x>) (global.get $g))
//     ==>
//   (ref.eq (ref.as_non_null <x>) (global.get $outer))
//
// when `$g` is an immutable global initialized to a `struct.new`, `$S` (and all
// subtypes in `<x>`'s static type cone) are only instantiated in global
// initializers, and `$g` is stored in field `$f` of at most one instance
// `$outer` in that cone:
//   - 0 matching instances -> folds to `(block (drop <checkedX>) (i32.const
//   0))`
//   - 1 matching instance  -> rewrites to `(ref.eq <checkedX> (global.get
//   $outer))`
//
// Here `<checkedX>` preserves the null trap of `struct.get` via
// `ref.as_non_null` unless `<x>` is already non-nullable or
// `--traps-never-happen` is enabled.
//
// Unlike `--gsi`, nested `struct.new`s inside global initializers (such as
// inline custom-descriptor vtables inside singleton object globals) are
// supported and hoisted on demand into top-level immutable globals.
//
// Motivating pattern: after `--gsi` devirtualizes a 2-implementation interface
// call into `(select $f1 $f2 (ref.eq (struct.get $vtable $slot $vt) (global.get
// $I.impl)))`, promoting the `ref.eq` eliminates the slot load, exposes direct
// vtable identity to downstream passes (`GUFA`, `LocalCSE`, `--gto`), and
// allows single-use interface marker tokens to become dead.
//

#include <iostream>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "ir/find_all.h"
#include "ir/module-utils.h"
#include "ir/names.h"
#include "ir/subtypes.h"
#include "pass.h"
#include "support/debug.h"
#include "support/hash.h"
#include "wasm-builder.h"
#include "wasm-traversal.h"
#include "wasm.h"

#define DEBUG_TYPE "global-struct-ref-eq"

namespace wasm {

namespace {

struct TypeFieldKey {
  HeapType type;
  Index field;

  bool operator==(const TypeFieldKey& o) const {
    return type == o.type && field == o.field;
  }
};

struct TypeFieldKeyHash {
  size_t operator()(const TypeFieldKey& k) const {
    auto h = std::hash<HeapType>{}(k.type);
    rehash(h, k.field);
    return h;
  }
};

struct GlobalStructRefEq : public Pass {
  // Only modifies expressions (may drop nullability on ref.eq operand via
  // ref.as_non_null, never invalidates local non-nullability).
  bool requiresNonNullableLocalFixups() override { return false; }

  // Map from canonical global-field key -> struct instances of exact type
  // holding that canonical global in that field.
  using HolderList = std::vector<StructNew*>;

  // Exact types that cannot be assumed global-only (instantiated outside global
  // initializers, public, or shared), and their upward closure for inexact
  // reads.
  std::unordered_set<HeapType> unoptimizableExact;
  std::unordered_set<HeapType> unoptimizableInexact;

  // (exactOwnerType, fieldIdx) pairs where at least one global struct instance
  // stores an expression we cannot prove distinct from a canonical global
  // (e.g., an imported or mutable global).
  std::unordered_set<TypeFieldKey, TypeFieldKeyHash> opaqueFields;

  // For each (exactOwnerType, fieldIdx), maps canonical target global Name ->
  // all global StructNew* instances of `exactOwnerType` storing that global in
  // `fieldIdx`.
  std::unordered_map<TypeFieldKey,
                     std::unordered_map<Name, HolderList>,
                     TypeFieldKeyHash>
    holdersByTypeField;

  // All non-imported immutable globals whose canonical value is a StructNew.
  std::unordered_set<Name> canonicalStructGlobals;

  // Ownership and existing top-level immutable global names for StructNew nodes
  // inside global initializers (used for on-demand hoisting).
  std::unordered_map<StructNew*, Global*> ownerGlobal;
  std::unordered_map<StructNew*, Name> topLevelGlobalOf;

  // Pending rewrites collected during parallel function analysis or sequential
  // walk; hoisting is performed on demand.
  Index numHoisted = 0;
  Index numPromoted = 0;
  Index numFoldedZero = 0;

  // Resolves an expression in a global initializer or ref.eq operand to either:
  //   - A canonical non-imported immutable global initialized to a StructNew
  //     (returned Name is non-empty, `knownNonMatching` = false),
  //   - A value provably distinct from every canonical StructNew global, such
  //     as RefNull or an inline StructNew (`knownNonMatching` = true), or
  //   - Unknown / potentially aliasing (`knownNonMatching` = false, empty
  //   Name).
  struct ResolvedTarget {
    Name canonicalGlobal;
    bool knownNonMatching = false;
  };

  ResolvedTarget resolveGlobalValue(Module& wasm,
                                    Expression* expr,
                                    bool allowCastUnwrap) const {
    std::unordered_set<Name> visited;
    while (expr) {
      if (auto* as = expr->dynCast<RefAs>(); as && as->op == RefAsNonNull) {
        if (allowCastUnwrap || as->value->type.isNonNullableRef()) {
          expr = as->value;
          continue;
        }
        return {};
      }
      if (auto* cast = expr->dynCast<RefCast>()) {
        if (allowCastUnwrap && !cast->desc) {
          expr = cast->ref;
          continue;
        }
        return {};
      }
      if (expr->is<RefNull>() || expr->is<StructNew>()) {
        return {Name(), true};
      }
      if (auto* get = expr->dynCast<GlobalGet>()) {
        if (!visited.insert(get->name).second) {
          return {};
        }
        auto* g = wasm.getGlobal(get->name);
        if (g->imported() || g->mutable_ || !g->init) {
          return {};
        }
        // Unwrap trivial casts on the global's init to see if it directly
        // allocates a StructNew.
        Expression* init = g->init;
        while (true) {
          if (auto* as = init->dynCast<RefAs>(); as && as->op == RefAsNonNull) {
            init = as->value;
          } else if (auto* cast = init->dynCast<RefCast>();
                     cast && !cast->desc) {
            init = cast->ref;
          } else {
            break;
          }
        }
        if (init->is<StructNew>()) {
          return {g->name, false};
        }
        // Follow alias chains (e.g., global $a = (global.get $b)).
        expr = init;
        continue;
      }
      return {};
    }
    return {};
  }

  // Computes which struct HeapTypes are instantiated exclusively in global
  // initializers, then indexes all immutable ref fields of those instances.
  void analyzeGlobals(Module& wasm) {
    auto publicTypes =
      ModuleUtils::getPublicHeapTypes(wasm, getPassOptions().worldMode);
    for (auto type : publicTypes) {
      if (type.isStruct()) {
        unoptimizableExact.insert(type);
      }
    }

    auto markNonGlobalNew = [&](Expression* expr,
                                std::unordered_set<HeapType>& out) {
      for (auto* curr : FindAll<StructNew>(expr).list) {
        if (curr->type.isRef()) {
          out.insert(curr->type.getHeapType());
        }
      }
    };

    using TypeSet = std::unordered_set<HeapType>;
    ModuleUtils::ParallelFunctionAnalysis<TypeSet> funcAnalysis(
      wasm, [&](Function* func, TypeSet& types) {
        if (!func->imported()) {
          markNonGlobalNew(func->body, types);
        }
      });
    for (auto& [_, types] : funcAnalysis.map) {
      unoptimizableExact.insert(types.begin(), types.end());
    }
    for (auto& table : wasm.tables) {
      if (table->init) {
        markNonGlobalNew(table->init, unoptimizableExact);
      }
    }
    for (auto& seg : wasm.elementSegments) {
      for (auto* item : seg->data) {
        markNonGlobalNew(item, unoptimizableExact);
      }
    }

    // Collect all StructNew nodes inside global initializers and mark shared
    // struct types as unoptimizable.
    std::vector<StructNew*> globalStructNews;
    for (auto& global : wasm.globals) {
      if (global->imported() || !global->init) {
        continue;
      }
      if (auto resolved = resolveGlobalValue(wasm, global->init, true);
          resolved.canonicalGlobal.is()) {
        canonicalStructGlobals.insert(resolved.canonicalGlobal);
      }
      if (!global->mutable_ && global->init->is<StructNew>()) {
        auto* sn = global->init->cast<StructNew>();
        topLevelGlobalOf[sn] = global->name;
        canonicalStructGlobals.insert(global->name);
      }
      for (auto* sn : FindAll<StructNew>(global->init).list) {
        if (sn->type == Type::unreachable || !sn->type.isRef()) {
          continue;
        }
        auto ht = sn->type.getHeapType();
        if (ht.isShared()) {
          unoptimizableExact.insert(ht);
          continue;
        }
        ownerGlobal[sn] = global.get();
        globalStructNews.push_back(sn);
      }
    }

    // Upward closure for inexact reads: if any subtype can be allocated outside
    // globals, none of its supertypes are safe for inexact reads.
    unoptimizableInexact = unoptimizableExact;
    for (auto type : unoptimizableExact) {
      for (auto sup = type.getDeclaredSuperType(); sup;
           sup = sup->getDeclaredSuperType()) {
        unoptimizableInexact.insert(*sup);
      }
    }

    // Index immutable reference fields of every global-only StructNew.
    for (auto* sn : globalStructNews) {
      HeapType ht = sn->type.getHeapType();
      if (unoptimizableExact.contains(ht)) {
        continue;
      }
      if (sn->isWithDefault()) {
        // Default values for reference fields are always ref.null, which can
        // never equal any canonical StructNew global.
        continue;
      }
      const auto& fields = ht.getStruct().fields;
      for (Index i = 0; i < fields.size(); i++) {
        if (fields[i].mutable_ == Mutable || !fields[i].type.isRef()) {
          continue;
        }
        auto resolved = resolveGlobalValue(wasm, sn->operands[i], true);
        TypeFieldKey key{ht, i};
        if (resolved.canonicalGlobal.is()) {
          holdersByTypeField[key][resolved.canonicalGlobal].push_back(sn);
        } else if (!resolved.knownNonMatching) {
          opaqueFields.insert(key);
        }
      }
    }
  }

  // Ensures `sn` has its own immutable top-level global, hoisting it out of its
  // enclosing global initializer if nested or inside a mutable global.
  Name ensureGlobal(Module& wasm, StructNew* sn) {
    if (auto it = topLevelGlobalOf.find(sn); it != topLevelGlobalOf.end()) {
      return it->second;
    }
    Name newName = Names::getValidGlobalName(
      wasm, Name("global.struct$hoisted$" + std::to_string(numHoisted++)));
    Builder builder(wasm);
    Global* newGlobal = wasm.addGlobal(
      builder.makeGlobal(newName, sn->type, sn, Builder::Immutable));

    struct Replacer : public PostWalker<Replacer> {
      GlobalStructRefEq& pass;
      Module& wasm;
      StructNew* target;
      Expression* replacement;
      Name newName;
      bool replaced = false;

      Replacer(GlobalStructRefEq& pass,
               Module& wasm,
               StructNew* target,
               Expression* replacement,
               Name newName)
        : pass(pass), wasm(wasm), target(target), replacement(replacement),
          newName(newName) {}

      void visitStructNew(StructNew* curr) {
        if (curr == target) {
          replaceCurrent(replacement);
          replaced = true;
          return;
        }
        // If `target` was nested inside an enclosing global-only StructNew,
        // index the newly hoisted global so chained promotions see `curr`.
        if (curr->type.isRef() && !curr->isWithDefault()) {
          HeapType ht = curr->type.getHeapType();
          if (!pass.unoptimizableExact.contains(ht)) {
            const auto& fields = ht.getStruct().fields;
            for (Index i = 0; i < curr->operands.size(); i++) {
              if (fields[i].mutable_ == Immutable && fields[i].type.isRef() &&
                  pass.resolveGlobalValue(wasm, curr->operands[i], true)
                      .canonicalGlobal == newName) {
                pass.holdersByTypeField[{ht, i}][newName].push_back(curr);
              }
            }
          }
        }
      }
    };
    Replacer replacer(
      *this, wasm, sn, builder.makeGlobalGet(newName, sn->type), newName);
    Global* oldOwner = ownerGlobal.at(sn);
    replacer.walk(oldOwner->init);
    assert(replacer.replaced);

    // Update ownership of `sn` and any StructNews still nested inside it so
    // subsequent hoists look in `newGlobal`.
    for (auto* inner : FindAll<StructNew>(sn).list) {
      ownerGlobal[inner] = newGlobal;
    }
    topLevelGlobalOf[sn] = newName;
    canonicalStructGlobals.insert(newName);
    return newName;
  }

  // Unwraps cast/non-null wrappers around a candidate StructGet when sound.
  StructGet* unwrapStructGet(Expression* expr) {
    bool tnh = getPassOptions().trapsNeverHappen;
    while (expr) {
      if (auto* get = expr->dynCast<StructGet>()) {
        return get;
      }
      if (auto* as = expr->dynCast<RefAs>(); as && as->op == RefAsNonNull) {
        if (tnh || as->value->type.isNonNullableRef()) {
          expr = as->value;
          continue;
        }
        return nullptr;
      }
      if (auto* cast = expr->dynCast<RefCast>(); cast && !cast->desc) {
        if (tnh) {
          expr = cast->ref;
          continue;
        }
        return nullptr;
      }
      return nullptr;
    }
    return nullptr;
  }

  void run(Module* module) override {
    if (!module->features.hasGC() ||
        getPassOptions().worldMode != WorldMode::Closed) {
      return;
    }

    analyzeGlobals(*module);
    if (canonicalStructGlobals.empty()) {
      return;
    }

    SubTypes subTypes(*module);
    bool tnh = getPassOptions().trapsNeverHappen;
    Builder builder(*module);

    auto makeCheckedRef = [&](Expression* ref) -> Expression* {
      if (tnh || ref->type.isNonNullableRef()) {
        return ref;
      }
      return builder.makeRefAs(RefAsNonNull, ref);
    };

    // Attempts one promotion step on `eq`. Returns:
    //   - the replacement Expression* (either folded-zero block or rewritten
    //     RefEq) if promoted, or
    //   - nullptr if no promotion applies.
    auto tryPromoteSide = [&](Expression* fieldSide,
                              Expression* globalSide) -> Expression* {
      auto* get = unwrapStructGet(fieldSide);
      if (!get || get->ref->type == Type::unreachable ||
          !get->ref->type.isRef() || get->ref->type.isBottomRef()) {
        return nullptr;
      }
      HeapType ownerHT = get->ref->type.getHeapType();
      if (!ownerHT.isStruct()) {
        return nullptr;
      }
      const auto& field = ownerHT.getStruct().fields[get->index];
      if (field.mutable_ == Mutable || !field.type.isRef()) {
        return nullptr;
      }

      bool isExact = get->ref->type.isExact();
      if (isExact ? unoptimizableExact.contains(ownerHT)
                  : unoptimizableInexact.contains(ownerHT)) {
        return nullptr;
      }

      // Target must resolve to a canonical immutable StructNew global.
      auto target = resolveGlobalValue(*module, globalSide, tnh);
      if (!target.canonicalGlobal.is()) {
        return nullptr;
      }
      Name targetGlobal = target.canonicalGlobal;

      // Collect all matching holders across `<x>`'s static type cone.
      std::vector<HeapType> cone;
      if (isExact) {
        cone.push_back(ownerHT);
      } else {
        cone = subTypes.getSubTypes(ownerHT);
      }

      StructNew* uniqueHolder = nullptr;
      for (HeapType sub : cone) {
        TypeFieldKey key{sub, get->index};
        if (opaqueFields.contains(key)) {
          return nullptr;
        }
        auto tfIt = holdersByTypeField.find(key);
        if (tfIt == holdersByTypeField.end()) {
          continue;
        }
        auto gIt = tfIt->second.find(targetGlobal);
        if (gIt == tfIt->second.end()) {
          continue;
        }
        for (StructNew* holder : gIt->second) {
          if (uniqueHolder) {
            // More than one instance in the cone holds `targetGlobal`.
            return nullptr;
          }
          uniqueHolder = holder;
        }
      }

      Expression* checkedRef = makeCheckedRef(get->ref);
      if (!uniqueHolder) {
        numFoldedZero++;
        return builder.makeBlock(
          {builder.makeDrop(checkedRef), builder.makeConst(int32_t(0))});
      }

      Name outerGlobal = ensureGlobal(*module, uniqueHolder);
      numPromoted++;
      return builder.makeRefEq(
        checkedRef,
        builder.makeGlobalGet(outerGlobal,
                              module->getGlobal(outerGlobal)->type));
    };

    struct Rewriter : public WalkerPass<PostWalker<Rewriter>> {
      std::function<Expression*(Expression*, Expression*)> tryPromote;

      void visitRefEq(RefEq* curr) {
        if (curr->type == Type::unreachable ||
            curr->left->type == Type::unreachable ||
            curr->right->type == Type::unreachable) {
          return;
        }
        // Loop to catch chained promotions (e.g., struct.get of struct.get).
        Expression* rep = nullptr;
        RefEq* curEq = curr;
        for (Index depth = 0; depth < 16; depth++) {
          Expression* next = tryPromote(curEq->left, curEq->right);
          if (!next) {
            next = tryPromote(curEq->right, curEq->left);
          }
          if (!next) {
            break;
          }
          rep = next;
          curEq = next->dynCast<RefEq>();
          if (!curEq) {
            break;
          }
        }
        if (rep) {
          replaceCurrent(rep);
        }
      }
    };

    // Walk functions sequentially because on-demand hoisting mutates module
    // globals and holder indices.
    Rewriter rewriter;
    rewriter.tryPromote = tryPromoteSide;
    for (auto& func : module->functions) {
      if (!func->imported()) {
        rewriter.walkFunctionInModule(func.get(), module);
      }
    }

    if (numHoisted > 0) {
      PassRunner runner(module);
      runner.add("reorder-globals-always");
      runner.setIsNested(true);
      runner.run();
    }

    if (isDebugEnabled(DEBUG_TYPE)) {
      std::cerr << "[global-struct-ref-eq] promoted " << numPromoted
                << " ref.eqs, folded " << numFoldedZero << " to 0, hoisted "
                << numHoisted << " nested globals\n";
    }
  }
};

} // namespace

Pass* createGlobalStructRefEqPass() { return new GlobalStructRefEq(); }

} // namespace wasm
