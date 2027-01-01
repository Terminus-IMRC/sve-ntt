// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#ifndef SVENTT_OPTIONS_HPP_INCLUDED
#define SVENTT_OPTIONS_HPP_INCLUDED

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "sventt/twiddle.hpp"

namespace sventt {

enum class PrecomputeMode { exact, approximate };

template <class... Ts> struct OptionSet {};

template <class... Ts> struct TypeList {};

template <class Key, auto V> struct ValueOption {
  using option_key = Key;
  static constexpr auto value = V;
};

template <class Key, class T> struct TypeOption {
  using option_key = Key;
  using type = T;
};

template <class Key> struct FlagOption {
  using option_key = Key;
};

template <class Key, class... Ts> struct TypeListOption {
  using option_key = Key;
  using type = TypeList<Ts...>;
};

namespace option_key {

struct ModularMultiplier {};
struct TransformLength {};
struct InverseFactor {};
struct StageLength {};
struct InnerKernel {};
struct Transposition {};
struct ColumnPacking {};
struct TwiddlePacking {};
struct BufferPadding {};
struct BlockPadding {};
struct BlockRows {};
struct UnrollAmount {};
struct LazyBound {};
struct TwiddleMode {};
struct FuseTwiddle {};
struct TransposeInPlace {};
struct ModulusType {};
struct Layers {};
struct OuterLayer {};
struct SeparateTwiddle {};
struct ModulusValue {};
struct Generator {};

struct TransposeBlockRows {};
struct BlockCols {};
struct LoadBlock {};
struct LoadBlockRow {};
struct LoadBlockColumn {};
struct ShuffleStageCount {};

} // namespace option_key

template <class... Keys> struct OptionKeyList {};

namespace detail {

template <class...> inline constexpr bool dependent_false_v{false};

template <class... Lists> struct ConcatOptionKeyLists;

template <> struct ConcatOptionKeyLists<> {
  using type = OptionKeyList<>;
};

template <class... Keys> struct ConcatOptionKeyLists<OptionKeyList<Keys...>> {
  using type = OptionKeyList<Keys...>;
};

template <class... First, class... Second, class... Rest>
struct ConcatOptionKeyLists<OptionKeyList<First...>, OptionKeyList<Second...>,
                            Rest...> {
  using type = typename ConcatOptionKeyLists<OptionKeyList<First..., Second...>,
                                             Rest...>::type;
};

template <class T> struct IsOptionSet : std::false_type {};

template <class... Options>
struct IsOptionSet<OptionSet<Options...>> : std::true_type {};

template <class T> inline constexpr bool is_option_set_v{IsOptionSet<T>::value};

template <class T> struct IsTypeList : std::false_type {};

template <class... Ts> struct IsTypeList<TypeList<Ts...>> : std::true_type {};

template <class T> inline constexpr bool is_type_list_v{IsTypeList<T>::value};

template <class Option> struct IsValueOption : std::false_type {};

template <class Key, auto V>
struct IsValueOption<ValueOption<Key, V>> : std::true_type {};

template <class Option>
inline constexpr bool is_value_option_v{IsValueOption<Option>::value};

template <class Option> struct IsTypeOption : std::false_type {};

template <class Key, class T>
struct IsTypeOption<TypeOption<Key, T>> : std::true_type {};

template <class Key, class... Ts>
struct IsTypeOption<TypeListOption<Key, Ts...>> : std::true_type {};

template <class Option>
inline constexpr bool is_type_option_v{IsTypeOption<Option>::value};

template <class Option> struct OptionPayloadType {
  using type = void;
};

template <class Key, class T> struct OptionPayloadType<TypeOption<Key, T>> {
  using type = T;
};

template <class Key, class... Ts>
struct OptionPayloadType<TypeListOption<Key, Ts...>> {
  using type = TypeList<Ts...>;
};

template <class Key, class... Options> struct OptionFinder;

template <class Key> struct OptionFinder<Key> {
  static constexpr bool found{false};
  static constexpr std::size_t count{0};
  using type = void;
};

template <class Key, class Option, class... Rest>
struct OptionFinder<Key, Option, Rest...> {
  static constexpr bool match{std::is_same_v<typename Option::option_key, Key>};
  using rest_type = OptionFinder<Key, Rest...>;
  static constexpr bool found{match || rest_type::found};
  static constexpr std::size_t count{(match ? std::size_t{1} : std::size_t{0}) +
                                     rest_type::count};
  using type = std::conditional_t<match, Option, typename rest_type::type>;
};

template <class OptionsType, class Key> struct HasOption;

template <class... Options, class Key>
struct HasOption<OptionSet<Options...>, Key>
    : std::bool_constant<OptionFinder<Key, Options...>::count == 1> {};

template <class Finder, std::size_t Count, bool IsType>
struct OptionTypeLookupImpl;

template <class Finder, bool IsType>
struct OptionTypeLookupImpl<Finder, 0, IsType> {
  static_assert(dependent_false_v<Finder>, "required type option is missing");
  using type = void;
};

template <class Finder, bool IsType>
struct OptionTypeLookupImpl<Finder, 1, IsType> {
  static_assert(IsType, "option does not carry a type");
  using type = typename OptionPayloadType<typename Finder::type>::type;
};

template <class Finder, std::size_t Count, bool IsType>
struct OptionTypeLookupImpl {
  static_assert(dependent_false_v<Finder>,
                "duplicate option key in option set");
  using type = void;
};

template <class OptionsType, class Key> struct OptionTypeLookup;

template <class... Options, class Key>
struct OptionTypeLookup<OptionSet<Options...>, Key> {
  using finder = OptionFinder<Key, Options...>;
  using type = typename OptionTypeLookupImpl<
      finder, finder::count, is_type_option_v<typename finder::type>>::type;
};

template <class Finder, std::size_t Count, bool IsType, class Default>
struct OptionTypeOrDefaultLookupImpl;

template <class Finder, bool IsType, class Default>
struct OptionTypeOrDefaultLookupImpl<Finder, 0, IsType, Default> {
  using type = Default;
};

template <class Finder, class Default>
struct OptionTypeOrDefaultLookupImpl<Finder, 1, true, Default> {
  using type = typename OptionPayloadType<typename Finder::type>::type;
};

template <class Finder, bool IsType, class Default>
struct OptionTypeOrDefaultLookupImpl<Finder, 1, IsType, Default> {
  static_assert(dependent_false_v<Finder>, "option does not carry a type");
  using type = Default;
};

template <class Finder, std::size_t Count, bool IsType, class Default>
struct OptionTypeOrDefaultLookupImpl {
  static_assert(dependent_false_v<Finder>,
                "duplicate option key in option set");
  using type = Default;
};

template <class OptionsType, class Key, class Default>
struct OptionTypeOrDefaultLookup;

template <class... Options, class Key, class Default>
struct OptionTypeOrDefaultLookup<OptionSet<Options...>, Key, Default> {
  using finder = OptionFinder<Key, Options...>;
  using type = typename OptionTypeOrDefaultLookupImpl<
      finder, finder::count, is_type_option_v<typename finder::type>,
      Default>::type;
};

template <class OptionsType, class Key> struct OptionValueLookup;

template <class... Options, class Key>
struct OptionValueLookup<OptionSet<Options...>, Key> {
  using finder = OptionFinder<Key, Options...>;

  static constexpr auto get(void) {
    if constexpr (finder::count == 0) {
      static_assert(dependent_false_v<Key>, "required value option is missing");
      return 0;
    } else if constexpr (finder::count != 1) {
      static_assert(dependent_false_v<Key>,
                    "duplicate option key in option set");
      return 0;
    } else if constexpr (!is_value_option_v<typename finder::type>) {
      static_assert(dependent_false_v<Key>, "option does not carry a value");
      return 0;
    } else {
      using option_type = typename finder::type;
      return option_type::value;
    }
  }
};

template <class OptionsType, class Key, auto Default>
struct OptionValueOrDefaultLookup;

template <class... Options, class Key, auto Default>
struct OptionValueOrDefaultLookup<OptionSet<Options...>, Key, Default> {
  using finder = OptionFinder<Key, Options...>;

  static constexpr auto get(void) {
    if constexpr (finder::count == 0) {
      return Default;
    } else if constexpr (finder::count != 1) {
      static_assert(dependent_false_v<Key>,
                    "duplicate option key in option set");
      return Default;
    } else if constexpr (!is_value_option_v<typename finder::type>) {
      static_assert(dependent_false_v<Key>, "option does not carry a value");
      return Default;
    } else {
      using option_type = typename finder::type;
      return option_type::value;
    }
  }
};

template <class Option, class AllowedKeys> struct IsAllowedOption;

template <class Option, class... Keys>
struct IsAllowedOption<Option, OptionKeyList<Keys...>>
    : std::bool_constant<(std::is_same_v<typename Option::option_key, Keys> ||
                          ...)> {};

template <class OptionsType, class AllowedKeys> struct OptionsAllowed;

template <class... Options, class AllowedKeys>
struct OptionsAllowed<OptionSet<Options...>, AllowedKeys>
    : std::bool_constant<(IsAllowedOption<Options, AllowedKeys>::value &&
                          ...)> {};

template <class... Options> struct OptionsUnique;

template <> struct OptionsUnique<> : std::true_type {};

template <class Option, class... Rest>
struct OptionsUnique<Option, Rest...>
    : std::bool_constant<((!std::is_same_v<typename Option::option_key,
                                           typename Rest::option_key>) &&
                          ...) &&
                         OptionsUnique<Rest...>::value> {};

template <class OptionsType> struct OptionsUniqueSet;

template <class... Options>
struct OptionsUniqueSet<OptionSet<Options...>> : OptionsUnique<Options...> {};

template <class OptionsType, class AllowedKeys>
constexpr bool validate_options(void) {
  static_assert(is_option_set_v<OptionsType>,
                "options must be an OptionSet value");
  if constexpr (is_option_set_v<OptionsType>) {
    static_assert(OptionsUniqueSet<OptionsType>::value,
                  "duplicate option key in option set");
    static_assert(OptionsAllowed<OptionsType, AllowedKeys>::value,
                  "unsupported option for this class");
    return OptionsUniqueSet<OptionsType>::value &&
           OptionsAllowed<OptionsType, AllowedKeys>::value;
  } else {
    return false;
  }
}

template <class Option, class Set> struct PrependOption;

template <class Option, class... Options>
struct PrependOption<Option, OptionSet<Options...>> {
  using type = OptionSet<Option, Options...>;
};

template <class AllowedKeys, class... Options> struct FilterOptions;

template <class AllowedKeys> struct FilterOptions<AllowedKeys> {
  using type = OptionSet<>;
};

template <class AllowedKeys, class Option, class... Rest>
struct FilterOptions<AllowedKeys, Option, Rest...> {
  using rest_type = typename FilterOptions<AllowedKeys, Rest...>::type;
  using type =
      std::conditional_t<IsAllowedOption<Option, AllowedKeys>::value,
                         typename PrependOption<Option, rest_type>::type,
                         rest_type>;
};

template <class OptionsType, class AllowedKeys> struct FilterOptionSet;

template <class... Options, class AllowedKeys>
struct FilterOptionSet<OptionSet<Options...>, AllowedKeys> {
  using type = typename FilterOptions<AllowedKeys, Options...>::type;
};

template <class Option, class OldKey, class NewKey> struct RenameOne;

template <class Key, auto V, class OldKey, class NewKey>
struct RenameOne<ValueOption<Key, V>, OldKey, NewKey> {
  using key = std::conditional_t<std::is_same_v<Key, OldKey>, NewKey, Key>;
  using type = ValueOption<key, V>;
};

template <class Key, class T, class OldKey, class NewKey>
struct RenameOne<TypeOption<Key, T>, OldKey, NewKey> {
  using key = std::conditional_t<std::is_same_v<Key, OldKey>, NewKey, Key>;
  using type = TypeOption<key, T>;
};

template <class Key, class OldKey, class NewKey>
struct RenameOne<FlagOption<Key>, OldKey, NewKey> {
  using key = std::conditional_t<std::is_same_v<Key, OldKey>, NewKey, Key>;
  using type = FlagOption<key>;
};

template <class Key, class... Ts, class OldKey, class NewKey>
struct RenameOne<TypeListOption<Key, Ts...>, OldKey, NewKey> {
  using key = std::conditional_t<std::is_same_v<Key, OldKey>, NewKey, Key>;
  using type = TypeListOption<key, Ts...>;
};

template <class OptionsType, class OldKey, class NewKey> struct RenameOptionSet;

template <class OldKey, class NewKey>
struct RenameOptionSet<OptionSet<>, OldKey, NewKey> {
  using type = OptionSet<>;
};

template <class OldKey, class NewKey, class Option, class... Rest>
struct RenameOptionSet<OptionSet<Option, Rest...>, OldKey, NewKey> {
  using renamed = typename RenameOne<Option, OldKey, NewKey>::type;
  using rest_type =
      typename RenameOptionSet<OptionSet<Rest...>, OldKey, NewKey>::type;
  using type = typename PrependOption<renamed, rest_type>::type;
};

template <class OptionsType, class Key> struct RemoveOption;

template <class Key> struct RemoveOption<OptionSet<>, Key> {
  using type = OptionSet<>;
};

template <class Key, class Option, class... Rest>
struct RemoveOption<OptionSet<Option, Rest...>, Key> {
  using rest_type = typename RemoveOption<OptionSet<Rest...>, Key>::type;
  using type =
      std::conditional_t<std::is_same_v<typename Option::option_key, Key>,
                         rest_type,
                         typename PrependOption<Option, rest_type>::type>;
};

template <class... Options> struct ConcatOptionSets;

template <class... First, class... Second>
struct ConcatOptionSets<OptionSet<First...>, OptionSet<Second...>> {
  using type = OptionSet<First..., Second...>;

  static_assert(OptionsUnique<First..., Second...>::value,
                "duplicate option key in OptionSet concatenation");
};

template <class OptionsType, class AllowedKeys>
constexpr auto filter_options_value(void) {
  return typename FilterOptionSet<OptionsType, AllowedKeys>::type{};
}

template <class OptionsType, class OldKey, class NewKey>
constexpr auto rename_option_key_value(void) {
  return typename RenameOptionSet<OptionsType, OldKey, NewKey>::type{};
}

template <class OptionsType, class Key>
constexpr auto remove_option_value(void) {
  return typename RemoveOption<OptionsType, Key>::type{};
}

} // namespace detail

template <class... First, class... Second>
constexpr auto operator+(OptionSet<First...>, OptionSet<Second...>) ->
    typename detail::ConcatOptionSets<OptionSet<First...>,
                                      OptionSet<Second...>>::type {
  return {};
}

template <class... Lists>
using concat_option_key_lists_t =
    typename detail::ConcatOptionKeyLists<Lists...>::type;

template <class... Mixins>
using option_keys_of =
    concat_option_key_lists_t<typename Mixins::option_keys...>;

template <auto Options, class Key>
inline constexpr bool has_option_v{
    detail::HasOption<std::remove_cvref_t<decltype(Options)>, Key>::value};

template <auto Options, class Key>
using option_type_t =
    typename detail::OptionTypeLookup<std::remove_cvref_t<decltype(Options)>,
                                      Key>::type;

template <auto Options, class Key, class Default>
using option_type_or_t = typename detail::OptionTypeOrDefaultLookup<
    std::remove_cvref_t<decltype(Options)>, Key, Default>::type;

template <auto Options, class Key>
inline constexpr auto option_value =
    detail::OptionValueLookup<std::remove_cvref_t<decltype(Options)>,
                              Key>::get();

template <auto Options, class Key, auto Default>
inline constexpr auto option_value_or =
    detail::OptionValueOrDefaultLookup<std::remove_cvref_t<decltype(Options)>,
                                       Key, Default>::get();

template <auto Options, class AllowedKeys>
inline constexpr bool validate_options_v =
    detail::validate_options<std::remove_cvref_t<decltype(Options)>,
                             AllowedKeys>();

template <auto Options, class AllowedKeys>
inline constexpr auto filter_options_v =
    detail::filter_options_value<std::remove_cvref_t<decltype(Options)>,
                                 AllowedKeys>();

template <auto Options, class OldKey, class NewKey>
inline constexpr auto rename_option_key_v =
    detail::rename_option_key_value<std::remove_cvref_t<decltype(Options)>,
                                    OldKey, NewKey>();

template <auto Options, class Key>
inline constexpr auto remove_option_v =
    detail::remove_option_value<std::remove_cvref_t<decltype(Options)>, Key>();

template <class OptionsType, class AllowedKeys>
inline constexpr bool options_allowed_v{
    detail::OptionsAllowed<OptionsType, AllowedKeys>::value};

namespace option {

struct ModularMultiplierMixin {
  template <class T>
  static constexpr OptionSet<TypeOption<option_key::ModularMultiplier, T>>
      ModularMultiplier{};

  using option_keys = OptionKeyList<option_key::ModularMultiplier>;
};

struct TransformLengthMixin {
  template <std::uint64_t N>
  static constexpr OptionSet<ValueOption<option_key::TransformLength, N>>
      TransformLength{};

  using option_keys = OptionKeyList<option_key::TransformLength>;
};

struct InverseFactorMixin {
  template <std::uint64_t N>
  static constexpr OptionSet<ValueOption<option_key::InverseFactor, N>>
      InverseFactor{};

  using option_keys = OptionKeyList<option_key::InverseFactor>;
};

struct StageLengthMixin {
  template <std::uint64_t N>
  static constexpr OptionSet<ValueOption<option_key::StageLength, N>>
      StageLength{};

  using option_keys = OptionKeyList<option_key::StageLength>;
};

struct InnerKernelMixin {
  template <class T>
  static constexpr OptionSet<TypeOption<option_key::InnerKernel, T>>
      InnerKernel{};

  using option_keys = OptionKeyList<option_key::InnerKernel>;
};

struct TranspositionMixin {
  template <class T>
  static constexpr OptionSet<TypeOption<option_key::Transposition, T>>
      Transposition{};

  using option_keys = OptionKeyList<option_key::Transposition>;
};

struct ColumnPackingMixin {
  template <class T>
  static constexpr OptionSet<TypeOption<option_key::ColumnPacking, T>>
      ColumnPacking{};

  using option_keys = OptionKeyList<option_key::ColumnPacking>;
};

struct TwiddlePackingMixin {
  template <class T>
  static constexpr OptionSet<TypeOption<option_key::TwiddlePacking, T>>
      TwiddlePacking{};

  using option_keys = OptionKeyList<option_key::TwiddlePacking>;
};

struct BufferPaddingMixin {
  template <std::uint64_t N>
  static constexpr OptionSet<ValueOption<option_key::BufferPadding, N>>
      BufferPadding{};

  using option_keys = OptionKeyList<option_key::BufferPadding>;
};

struct BlockPaddingMixin {
  template <std::uint64_t N>
  static constexpr OptionSet<ValueOption<option_key::BlockPadding, N>>
      BlockPadding{};

  using option_keys = OptionKeyList<option_key::BlockPadding>;
};

struct BlockRowsMixin {
  template <std::uint64_t N>
  static constexpr OptionSet<ValueOption<option_key::BlockRows, N>> BlockRows{};

  using option_keys = OptionKeyList<option_key::BlockRows>;
};

struct UnrollAmountMixin {
  template <std::uint64_t N>
  static constexpr OptionSet<ValueOption<option_key::UnrollAmount, N>>
      UnrollAmount{};

  using option_keys = OptionKeyList<option_key::UnrollAmount>;
};

struct LazyBoundMixin {
  template <std::uint64_t N>
  static constexpr OptionSet<ValueOption<option_key::LazyBound, N>> LazyBound{};

  using option_keys = OptionKeyList<option_key::LazyBound>;
};

struct TwiddleModeMixin {
  template <TwiddleTableMode Mode>
  static constexpr OptionSet<ValueOption<option_key::TwiddleMode, Mode>>
      TwiddleMode{};

  using option_keys = OptionKeyList<option_key::TwiddleMode>;
};

struct FuseTwiddleMixin {
  static constexpr OptionSet<FlagOption<option_key::FuseTwiddle>> FuseTwiddle{};

  using option_keys = OptionKeyList<option_key::FuseTwiddle>;
};

struct TransposeInPlaceMixin {
  static constexpr OptionSet<FlagOption<option_key::TransposeInPlace>>
      TransposeInPlace{};

  using option_keys = OptionKeyList<option_key::TransposeInPlace>;
};

struct ModulusTypeMixin {
  template <class T>
  static constexpr OptionSet<TypeOption<option_key::ModulusType, T>>
      ModulusType{};

  using option_keys = OptionKeyList<option_key::ModulusType>;
};

struct LayersMixin {
  template <class... Ts>
  static constexpr OptionSet<TypeListOption<option_key::Layers, Ts...>>
      Layers{};

  using option_keys = OptionKeyList<option_key::Layers>;
};

struct OuterLayerMixin {
  template <class T>
  static constexpr OptionSet<TypeOption<option_key::OuterLayer, T>>
      OuterLayer{};

  using option_keys = OptionKeyList<option_key::OuterLayer>;
};

struct SeparateTwiddleMixin {
  static constexpr OptionSet<FlagOption<option_key::SeparateTwiddle>>
      SeparateTwiddle{};

  using option_keys = OptionKeyList<option_key::SeparateTwiddle>;
};

struct ModulusValueMixin {
  template <std::uint64_t N>
  static constexpr OptionSet<ValueOption<option_key::ModulusValue, N>>
      ModulusValue{};

  using option_keys = OptionKeyList<option_key::ModulusValue>;
};

struct GeneratorMixin {
  template <std::uint64_t N>
  static constexpr OptionSet<ValueOption<option_key::Generator, N>> Generator{};

  using option_keys = OptionKeyList<option_key::Generator>;
};

struct TransposeBlockRowsMixin {
  template <std::uint64_t N>
  static constexpr OptionSet<ValueOption<option_key::TransposeBlockRows, N>>
      BlockRows{};

  using option_keys = OptionKeyList<option_key::TransposeBlockRows>;
};

struct BlockColsMixin {
  template <std::uint64_t N>
  static constexpr OptionSet<ValueOption<option_key::BlockCols, N>> BlockCols{};

  using option_keys = OptionKeyList<option_key::BlockCols>;
};

struct LoadBlockMixin {
  template <std::uint64_t N>
  static constexpr OptionSet<ValueOption<option_key::LoadBlock, N>> LoadBlock{};

  using option_keys = OptionKeyList<option_key::LoadBlock>;
};

struct LoadBlockRowMixin {
  template <std::uint64_t N>
  static constexpr OptionSet<ValueOption<option_key::LoadBlockRow, N>>
      LoadBlockRow{};

  using option_keys = OptionKeyList<option_key::LoadBlockRow>;
};

struct LoadBlockColumnMixin {
  template <std::uint64_t N>
  static constexpr OptionSet<ValueOption<option_key::LoadBlockColumn, N>>
      LoadBlockColumn{};

  using option_keys = OptionKeyList<option_key::LoadBlockColumn>;
};

struct ShuffleStageCountMixin {
  template <std::uint64_t N>
  static constexpr OptionSet<ValueOption<option_key::ShuffleStageCount, N>>
      ShuffleStageCount{};

  using option_keys = OptionKeyList<option_key::ShuffleStageCount>;
};

struct GenericCoreMixin : ModularMultiplierMixin,
                          TransformLengthMixin,
                          InverseFactorMixin,
                          InnerKernelMixin,
                          FuseTwiddleMixin,
                          TwiddleModeMixin {
  using option_keys =
      option_keys_of<ModularMultiplierMixin, TransformLengthMixin,
                     InverseFactorMixin, InnerKernelMixin, FuseTwiddleMixin,
                     TwiddleModeMixin>;
};

struct GenericScalarMixin : GenericCoreMixin {
  using option_keys = GenericCoreMixin::option_keys;
};

struct GenericVectorMixin : GenericCoreMixin,
                            BufferPaddingMixin,
                            UnrollAmountMixin,
                            TranspositionMixin,
                            TransposeInPlaceMixin {
  using option_keys =
      option_keys_of<GenericCoreMixin, BufferPaddingMixin, UnrollAmountMixin,
                     TranspositionMixin, TransposeInPlaceMixin>;
};

struct BlockedGenericMixin : GenericCoreMixin,
                             BlockPaddingMixin,
                             UnrollAmountMixin,
                             BlockRowsMixin,
                             TranspositionMixin {
  using option_keys =
      option_keys_of<GenericCoreMixin, BlockPaddingMixin, UnrollAmountMixin,
                     BlockRowsMixin, TranspositionMixin>;
};

struct RadixCommonMixin : ModularMultiplierMixin,
                          TransformLengthMixin,
                          StageLengthMixin,
                          InverseFactorMixin {
  using option_keys =
      option_keys_of<ModularMultiplierMixin, TransformLengthMixin,
                     StageLengthMixin, InverseFactorMixin>;
};

struct RadixVectorMixin : RadixCommonMixin, TwiddleModeMixin {
  using option_keys = option_keys_of<RadixCommonMixin, TwiddleModeMixin>;
};

struct LazyRadixScalarMixin : RadixCommonMixin, LazyBoundMixin {
  using option_keys = option_keys_of<RadixCommonMixin, LazyBoundMixin>;
};

struct LazyRadixVectorMixin : RadixVectorMixin {
  using option_keys = RadixVectorMixin::option_keys;
};

struct AVX512RadixVectorMixin : RadixVectorMixin,
                                ColumnPackingMixin,
                                TwiddlePackingMixin {
  using option_keys =
      option_keys_of<RadixVectorMixin, ColumnPackingMixin, TwiddlePackingMixin>;
};

struct ExtendedHarveyMixin : RadixCommonMixin {
  using option_keys = RadixCommonMixin::option_keys;
};

struct TransposeTwoDimensionalMixin : TransposeBlockRowsMixin, BlockColsMixin {
  using option_keys = option_keys_of<TransposeBlockRowsMixin, BlockColsMixin>;
};

struct TransposeSVEInRegisterRowFirstMixin : TransposeTwoDimensionalMixin,
                                             ShuffleStageCountMixin {
  using option_keys =
      option_keys_of<TransposeTwoDimensionalMixin, ShuffleStageCountMixin>;
};

struct TransposeSVEInRegisterExplicitBlockingMixin
    : TransposeSVEInRegisterRowFirstMixin,
      LoadBlockMixin {
  using option_keys =
      option_keys_of<TransposeSVEInRegisterRowFirstMixin, LoadBlockMixin>;
};

struct TransposeSVEInRegisterFullBlockingMixin
    : TransposeSVEInRegisterRowFirstMixin,
      LoadBlockRowMixin,
      LoadBlockColumnMixin {
  using option_keys = option_keys_of<TransposeSVEInRegisterRowFirstMixin,
                                     LoadBlockRowMixin, LoadBlockColumnMixin>;
};

struct IterativeNTTMixin : ModulusTypeMixin, TransformLengthMixin, LayersMixin {
  using option_keys =
      option_keys_of<ModulusTypeMixin, TransformLengthMixin, LayersMixin>;
};

struct RecursiveNTTMixin : ModulusTypeMixin,
                           TransformLengthMixin,
                           OuterLayerMixin,
                           InnerKernelMixin,
                           SeparateTwiddleMixin {
  using option_keys =
      option_keys_of<ModulusTypeMixin, TransformLengthMixin, OuterLayerMixin,
                     InnerKernelMixin, SeparateTwiddleMixin>;
};

struct ModulusMixin : ModulusValueMixin, GeneratorMixin {
  using option_keys = option_keys_of<ModulusValueMixin, GeneratorMixin>;
};

struct LazyModmulMixin : ModulusTypeMixin, LazyBoundMixin {
  using option_keys = option_keys_of<ModulusTypeMixin, LazyBoundMixin>;
};

} // namespace option

} // namespace sventt

#endif /* SVENTT_OPTIONS_HPP_INCLUDED */
