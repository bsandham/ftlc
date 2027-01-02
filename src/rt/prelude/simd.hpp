// MIT License, see LICENSE

//@section experimental/simd ?experimental
namespace experimental {
inline namespace parallelism_v2 {
struct element_aligned_tag {};
struct vector_aligned_tag {};
template <unsigned long N> struct overaligned_tag {};
inline constexpr element_aligned_tag element_aligned{};
inline constexpr vector_aligned_tag vector_aligned{};
template <unsigned long N> inline constexpr overaligned_tag<N> overaligned{};

template <class F> struct is_simd_flag_type : false_type {};
template <> struct is_simd_flag_type<element_aligned_tag> : true_type {};
template <> struct is_simd_flag_type<vector_aligned_tag> : true_type {};
template <unsigned long N> struct is_simd_flag_type<overaligned_tag<N>> : bool_constant<(N > 0 && (N & (N - 1)) == 0)> {};
template <class F> inline constexpr bool is_simd_flag_type_v = is_simd_flag_type<F>::value;

namespace simd_abi {
template <class T> inline constexpr int max_fixed_size = 32;
template <int N> struct fixed_size {
  static_assert(N > 0 && N <= 32, "unsupported SIMD width");
  static constexpr int size = N;
  // GNU vectors need a power of two. Only the first N lanes participate in memory operations and reductions.
  static constexpr int storage = N <= 1 ? 1 : 1 << (32 - __builtin_clz(N - 1));
};
struct scalar : fixed_size<1> {};
template <int N> struct __vector_abi : fixed_size<N> {};
template <class T> using native = __vector_abi<__builtin_ftl_vector_bytes() / sizeof(T)>;
template <class T> using compatible = __vector_abi<16 / sizeof(T)>;
}

template <class T, class A = simd_abi::compatible<T>> struct simd;
template <class T, class A = simd_abi::compatible<T>> struct simd_mask;
template <class A> struct is_abi_tag : false_type {};
template <int N> struct is_abi_tag<simd_abi::fixed_size<N>> : true_type {};
template <> struct is_abi_tag<simd_abi::scalar> : true_type {};
template <int N> struct is_abi_tag<simd_abi::__vector_abi<N>> : true_type {};
template <class A> inline constexpr bool is_abi_tag_v = is_abi_tag<A>::value;
namespace simd_abi {
template <class T, int N, class... A> struct deduce {};
template <class T, int N, class... A>
requires (is_arithmetic_v<T> && !is_same_v<T, bool> && N > 0 && N <= max_fixed_size<T> && (is_abi_tag_v<A> && ...))
struct deduce<T, N, A...> {
  using type = conditional_t<N == 1, scalar, conditional_t<N == native<T>::size, native<T>, fixed_size<N>>>;
};
template <class T, int N, class... A> using deduce_t = typename deduce<T, N, A...>::type;
}
template <class T, class A = simd_abi::compatible<T>> struct simd_size {};
template <class T, class A> requires (is_arithmetic_v<T> && !is_same_v<T, bool> && is_abi_tag_v<A>)
struct simd_size<T, A> : integral_constant<unsigned long, A::size> {};
template <class T, class A = simd_abi::compatible<T>> inline constexpr unsigned long simd_size_v = A::size;
template <class V> struct is_simd : false_type {};
template <class T, class A> struct is_simd<simd<T, A>> : true_type {};
template <class V> inline constexpr bool is_simd_v = is_simd<V>::value;
template <class V> struct is_simd_mask : false_type {};
template <class T, class A> struct is_simd_mask<simd_mask<T, A>> : true_type {};
template <class V> inline constexpr bool is_simd_mask_v = is_simd_mask<V>::value;

template <class V, class U, class F> inline constexpr bool __simd_memory =
  is_simd_flag_type_v<F> && is_arithmetic_v<U>
  && (is_same_v<U, bool> == (is_simd_mask_v<V> || is_same_v<V, bool>));

// A true lane has all bits set, matching vector comparisons and bitwise selection.
template <class T, class A> struct simd_mask {
  static_assert(is_arithmetic_v<T> && !is_same_v<T, bool> && (sizeof(T) <= 8 || is_same_v<T, long double>));
  using simd_type = simd<T, A>;
  using mask_type = simd_mask;
  using value_type = bool;
  using abi_type = A;
  using __word = typename __ftl_vmask<sizeof(T)>::type;
  using __vec = __ftl_gvec<__word, A::storage * sizeof(__word)>;
  alignas(sizeof(__vec)) __vec __v;
  static constexpr unsigned long size() noexcept { return A::size; }
  simd_mask() = default;
  explicit simd_mask(bool b) : __v(__vec::__splat(-int(b))) {}
  template <class G, unsigned long... I> simd_mask(G g, index_sequence<I...>)
      : __v{{__word(-int(bool(g(integral_constant<unsigned long, I>{}))))...}} {}
  template <class G> requires requires(G g) { g(integral_constant<unsigned long, 0>{}); }
  explicit simd_mask(G g) : simd_mask(g, make_index_sequence<A::size>{}) {}
  explicit simd_mask(__vec v) : __v(v) {}
  template <class U, class B> requires (A::size == B::size)
  explicit(!is_same_v<A, B> || !is_same_v<A, simd_abi::fixed_size<A::size>>)
  simd_mask(const simd_mask<U, B>& m) : __v(__builtin_convertvector(m.__v, __vec)) {}
  template <class F> requires is_simd_flag_type_v<F> simd_mask(const bool* p, F f) { copy_from(p, f); }
  template <class F> requires is_simd_flag_type_v<F> void copy_from(const bool* p, F) {
    if constexpr (A::storage != A::size) __v = {};
    for (int i = 0; i < A::size; ++i) __v[i] = -int(p[i]);
  }
  template <class F> requires is_simd_flag_type_v<F> void copy_to(bool* p, F) const {
    for (int i = 0; i < A::size; ++i) p[i] = __v[i] != 0;
  }
  struct reference {
    __word& __x;
    operator bool() const { return __x != 0; }
    reference operator=(bool b) { __x = -int(b); return *this; }
    reference operator=(const reference& r) { __x = r.__x; return *this; }
    friend void swap(reference&& a, reference&& b) noexcept {
      bool saved = a;
      a = b;
      b = saved;
    }
    friend void swap(bool& a, reference&& b) noexcept {
      bool saved = a;
      a = b;
      b = saved;
    }
    friend void swap(reference&& a, bool& b) noexcept {
      bool saved = a;
      a = b;
      b = saved;
    }
  };
  reference operator[](long i) { return reference{__v[i]}; }
  bool operator[](long i) const { return __v[i] != 0; }
  simd_mask operator!() const { return simd_mask(~__v); }
#define __FTL_MASK_OP(op) \
  template <class M> requires is_same_v<M, simd_mask> \
  simd_mask operator op(const M& b) const { return simd_mask(__v op b.__v); } \
  simd_mask& operator op##=(const simd_mask& b) { return *this = *this op b; }
  __FTL_MASK_OP(&) __FTL_MASK_OP(|) __FTL_MASK_OP(^)
#undef __FTL_MASK_OP
  simd_mask operator&&(const simd_mask& b) const { return *this & b; }
  simd_mask operator||(const simd_mask& b) const { return *this | b; }
  simd_mask operator!=(const simd_mask& b) const { return *this ^ b; }
  simd_mask operator==(const simd_mask& b) const { return !(*this ^ b); }
};

template <class U, class T> inline constexpr bool __simd_preserves =
  numeric_limits<T>::digits >= numeric_limits<U>::digits && (!is_signed_v<U> || is_signed_v<T>)
  && (!is_floating_point_v<U> || is_floating_point_v<T>);
template <class U, class T> inline constexpr bool __simd_input =
  is_arithmetic_v<U> ? (!is_same_v<U, bool> && (is_same_v<U, int> || (is_same_v<U, unsigned> && is_unsigned_v<T>)
                       || __simd_preserves<U, T>)) : is_convertible_v<U, T>;

template <class T, class A> struct simd {
  static_assert(is_arithmetic_v<T> && !is_same_v<T, bool> && (sizeof(T) <= 8 || is_same_v<T, long double>));
  using reference = T&;
  using value_type = T;
  using abi_type = A;
  using mask_type = simd_mask<T, A>;
  using __vec = __ftl_gvec<T, A::storage * sizeof(T)>;
  alignas(sizeof(__vec)) __vec __v;
  static constexpr unsigned long size() noexcept { return A::size; }
  simd() = default;
  template <class U> requires __simd_input<U, T>
  simd(U x) {
    if constexpr (__ftl_gv_simd && (sizeof(T) == 4 || sizeof(T) == 8)
                  && (sizeof(__vec) == 16 || (sizeof(__vec) == 32 && __builtin_ftl_vector_bytes() == 32))) {
      using I = typename __ftl_vmask<sizeof(T)>::type;
      constexpr int kind = sizeof(T) | (sizeof(__vec) == 32 ? 256 : 0);
      __builtin_ftl_vsplat(kind, &__v, __builtin_bit_cast(I, T(x)));
    } else __v = __vec::__splat(T(x));
  }
  template <class U> requires (__simd_preserves<U, T> && !is_same_v<T, U>
                              && is_same_v<A, simd_abi::fixed_size<A::size>>)
  simd(const simd<U, A>& x) : __v{} { for (int i = 0; i < A::size; ++i) __v[i] = T(x[i]); }
  explicit simd(__vec v) : __v(v) {}
  template <class G, unsigned long... I> simd(G g, index_sequence<I...>)
      : __v{{T(g(integral_constant<unsigned long, I>{}))...}} {}
  template <class G> requires __simd_input<remove_cvref_t<decltype(declval<G&>()(integral_constant<unsigned long, 0>{}))>, T>
  explicit simd(G g) : simd(g, make_index_sequence<A::size>{}) {}
  template <class U, class F> requires __simd_memory<simd, U, F>
  simd(const U* p, F f) { copy_from(p, f); }
  template <class U, class F> requires __simd_memory<simd, U, F>
  void copy_from(const U* p, F) {
    if constexpr (A::storage != A::size) __v = {};
    if constexpr (is_same_v<T, U>) __builtin_memcpy(&__v, p, A::size * sizeof(T));
    else for (int i = 0; i < A::size; ++i) __v[i] = T(p[i]);
  }
  template <class U, class F> requires __simd_memory<simd, U, F>
  void copy_to(U* p, F) const {
    if constexpr (is_same_v<T, U>) __builtin_memcpy(p, &__v, A::size * sizeof(T));
    else for (int i = 0; i < A::size; ++i) p[i] = U(__v[i]);
  }
  T& operator[](long i) { return __v[i]; }
  T operator[](long i) const { return __v[i]; }
  simd operator+() const { return *this; }
  simd operator-() const {
    if constexpr (sizeof(T) <= 8) return simd(-__v);
    else { simd r{}; for (int i = 0; i < A::size; ++i) r[i] = -__v[i]; return r; }
  }
  simd operator~() const requires is_integral_v<T> { return simd(~__v); }
  mask_type operator!() const { return *this == simd(0); }
  simd& operator++() { return *this += simd(1); }
  simd& operator--() { return *this -= simd(1); }
  simd operator++(int) { simd r = *this; ++*this; return r; }
  simd operator--(int) { simd r = *this; --*this; return r; }
// Avoid padding lanes (notably for division) and use scalar arithmetic for extended precision.
#define __FTL_SIMD_OP(op, valid) \
  friend simd operator op(const simd& a, const simd& b) requires (valid) { \
    if constexpr (A::storage == A::size && sizeof(T) <= 8) return simd(a.__v op b.__v); \
    else { simd r{}; for (int i = 0; i < A::size; ++i) r[i] = a[i] op b[i]; return r; } \
  } \
  simd& operator op##=(const simd& b) requires (valid) { return *this = *this op b; }
  __FTL_SIMD_OP(+, true) __FTL_SIMD_OP(-, true) __FTL_SIMD_OP(*, true) __FTL_SIMD_OP(/, true)
  __FTL_SIMD_OP(%, is_integral_v<T>) __FTL_SIMD_OP(&, is_integral_v<T>) __FTL_SIMD_OP(|, is_integral_v<T>)
  __FTL_SIMD_OP(^, is_integral_v<T>) __FTL_SIMD_OP(<<, is_integral_v<T>) __FTL_SIMD_OP(>>, is_integral_v<T>)
#undef __FTL_SIMD_OP
  simd operator<<(int n) const requires is_integral_v<T> { return simd(__v << n); }
  simd operator>>(int n) const requires is_integral_v<T> { return simd(__v >> n); }
  simd& operator<<=(int n) requires is_integral_v<T> { return *this = *this << n; }
  simd& operator>>=(int n) requires is_integral_v<T> { return *this = *this >> n; }
#define __FTL_SIMD_CMP(op) \
  friend mask_type operator op(const simd& a, const simd& b) { \
    if constexpr (sizeof(T) <= 8) return mask_type(a.__v op b.__v); \
    else { mask_type r{}; for (int i = 0; i < A::size; ++i) r[i] = a[i] op b[i]; return r; } \
  }
  __FTL_SIMD_CMP(==) __FTL_SIMD_CMP(!=) __FTL_SIMD_CMP(<) __FTL_SIMD_CMP(>) __FTL_SIMD_CMP(<=) __FTL_SIMD_CMP(>=)
#undef __FTL_SIMD_CMP
};

template <class T> using native_simd = simd<T, simd_abi::native<T>>;
template <class T> using native_simd_mask = simd_mask<T, simd_abi::native<T>>;
template <class T, int N> using fixed_size_simd = simd<T, simd_abi::fixed_size<N>>;
template <class T, int N> using fixed_size_simd_mask = simd_mask<T, simd_abi::fixed_size<N>>;
template <class T, class V> struct rebind_simd {};
template <class T, class U, class A> requires (is_arithmetic_v<T> && !is_same_v<T, bool>)
struct rebind_simd<T, simd<U, A>> { using type = simd<T, simd_abi::deduce_t<T, A::size, A>>; };
template <class T, class U, class A> requires (is_arithmetic_v<T> && !is_same_v<T, bool>)
struct rebind_simd<T, simd_mask<U, A>> { using type = simd_mask<T, simd_abi::deduce_t<T, A::size, A>>; };
template <class T, class V> using rebind_simd_t = typename rebind_simd<T, V>::type;
template <int N, class V> struct resize_simd {};
template <int N, class T, class A> struct resize_simd<N, simd<T, A>> { using type = simd<T, simd_abi::deduce_t<T, N, A>>; };
template <int N, class T, class A> struct resize_simd<N, simd_mask<T, A>> { using type = simd_mask<T, simd_abi::deduce_t<T, N, A>>; };
template <int N, class V> using resize_simd_t = typename resize_simd<N, V>::type;
template <class V, class U = typename V::value_type> struct memory_alignment {};
template <class V, class U> requires ((is_simd_v<V> || is_simd_mask_v<V>) && __simd_memory<V, U, element_aligned_tag>)
struct memory_alignment<V, U> : integral_constant<unsigned long, V::abi_type::storage * sizeof(U)> {};
template <class V, class U = typename V::value_type>
inline constexpr unsigned long memory_alignment_v = memory_alignment<V, U>::value;
// The ABI tags distinguish overloads but use the same storage at equal widths.
template <class T, class A> auto to_fixed_size(const simd<T, A>& x) { return fixed_size_simd<T, A::size>(x.__v); }
template <class T, class A> auto to_fixed_size(const simd_mask<T, A>& x) { return fixed_size_simd_mask<T, A::size>(x.__v); }
template <class T, int N> requires (N == simd_abi::native<T>::size)
native_simd<T> to_native(const fixed_size_simd<T, N>& x) { return native_simd<T>(x.__v); }
template <class T, int N> requires (N == simd_abi::native<T>::size)
native_simd_mask<T> to_native(const fixed_size_simd_mask<T, N>& x) { return native_simd_mask<T>(x.__v); }
template <class T, int N> requires (N == simd_abi::compatible<T>::size)
simd<T> to_compatible(const fixed_size_simd<T, N>& x) { return simd<T>(x.__v); }
template <class T, int N> requires (N == simd_abi::compatible<T>::size)
simd_mask<T> to_compatible(const fixed_size_simd_mask<T, N>& x) { return simd_mask<T>(x.__v); }
template <class U, class T, class A> auto static_simd_cast(const simd_mask<T, A>& x) {
  if constexpr (is_arithmetic_v<U>) return simd_mask<U, A>(x);
  else return U(x);
}
template <class U, class T, class A> auto static_simd_cast(const simd<T, A>& x) {
  if constexpr (is_arithmetic_v<U>) {
    if constexpr (is_same_v<T, U> || (is_integral_v<T> && is_integral_v<U> && sizeof(T) == sizeof(U)))
      return static_simd_cast<simd<U, A>>(x);
    else return static_simd_cast<fixed_size_simd<U, A::size>>(x);
  } else {
    static_assert(U::size() == A::size);
    if constexpr (A::storage == A::size && sizeof(T) <= 8 && sizeof(typename U::value_type) <= 8)
      return U(__builtin_convertvector(x.__v, typename U::__vec));
    else { U r{}; for (int i = 0; i < A::size; ++i) r[i] = static_cast<typename U::value_type>(x[i]); return r; }
  }
}
namespace __proposed { using std::experimental::static_simd_cast; }
template <class U, class T, class A, class D = typename decltype(static_simd_cast<U>(declval<simd<T, A>>()))::value_type>
requires __simd_preserves<T, D>
auto simd_cast(const simd<T, A>& x) {
  return static_simd_cast<U>(x);
}

// Copy only live lanes. A part can have padding even when the source does not.
template <class V, class U> V __simd_next(const U*& p) {
  V part{};
  __builtin_memcpy(&part.__v, p, V::size() * sizeof(U));
  p += V::size();
  return part;
}
template <class V, class T, class A>
requires (is_same_v<V, simd<T, typename V::abi_type>> && A::size % V::size() == 0)
auto split(const simd<T, A>& x) {
  array<V, A::size / V::size()> r{};
  const T* p = &x.__v[0];
  for (auto& part : r) part = __simd_next<V>(p);
  return r;
}
template <class V, class T, class A>
requires (is_same_v<V, simd_mask<T, typename V::abi_type>> && A::size % V::size() == 0)
auto split(const simd_mask<T, A>& x) {
  array<V, A::size / V::size()> r{};
  const auto* p = &x.__v[0];
  for (auto& part : r) part = __simd_next<V>(p);
  return r;
}
template <unsigned long... N, class T, class A> requires ((N + ...) == A::size)
auto split(const simd<T, A>& x) {
  const T* p = &x.__v[0];
  return tuple<simd<T, simd_abi::deduce_t<T, N>>...>{__simd_next<simd<T, simd_abi::deduce_t<T, N>>>(p)...};
}
template <unsigned long... N, class T, class A> requires ((N + ...) == A::size)
auto split(const simd_mask<T, A>& x) {
  const auto* p = &x.__v[0];
  return tuple<simd_mask<T, simd_abi::deduce_t<T, N>>...>{__simd_next<simd_mask<T, simd_abi::deduce_t<T, N>>>(p)...};
}
template <unsigned long N, class V> requires ((is_simd_v<V> || is_simd_mask_v<V>) && N > 0 && V::size() % N == 0)
auto split_by(const V& x) { return split<resize_simd_t<V::size() / N, V>>(x); }
template <class V, class U> void __simd_append(U*& p, const V& part) {
  __builtin_memcpy(p, &part.__v, V::size() * sizeof(U));
  p += V::size();
}
template <class T, class... A> auto concat(const simd<T, A>&... xs) {
  simd<T, simd_abi::deduce_t<T, (A::size + ...)>> r{};
  auto* p = &r.__v[0];
  (__simd_append(p, xs), ...);
  return r;
}
template <class T, class... A> auto concat(const simd_mask<T, A>&... xs) {
  simd_mask<T, simd_abi::deduce_t<T, (A::size + ...)>> r{};
  auto* p = &r.__v[0];
  (__simd_append(p, xs), ...);
  return r;
}
template <class V, unsigned long N> requires (is_simd_v<V> || is_simd_mask_v<V>)
auto concat(const array<V, N>& xs) {
  resize_simd_t<N * V::size(), V> r{};
  auto* p = &r.__v[0];
  for (const auto& part : xs) __simd_append(p, part);
  return r;
}
// Scalar masks share the reduction interface, without implicit integer conversions.
template <class B> requires is_same_v<B, bool> constexpr bool all_of(B x) { return x; }
template <class B> requires is_same_v<B, bool> constexpr bool any_of(B x) { return x; }
template <class B> requires is_same_v<B, bool> constexpr bool none_of(B x) { return !x; }
template <class B> requires is_same_v<B, bool> constexpr bool some_of(B) { return false; }
template <class B> requires is_same_v<B, bool> constexpr int popcount(B x) { return int(x); }
template <class B> requires is_same_v<B, bool> constexpr int find_first_set(B) { return 0; }
template <class B> requires is_same_v<B, bool> constexpr int find_last_set(B) { return 0; }
template <class T, class A> inline constexpr bool __simd_movemask =
  __ftl_gv_simd && A::size == A::storage && (sizeof(T) == 1 || sizeof(T) == 4 || sizeof(T) == 8)
  && (sizeof(simd_mask<T, A>) == 16 || (sizeof(simd_mask<T, A>) == 32 && __builtin_ftl_vector_bytes() == 32));
template <class T, class A> unsigned __simd_mask_bits(const simd_mask<T, A>& m) {
  // PMOVMSKB, MOVMSKPS or MOVMSKPD, with bit 4 selecting the 256-bit form.
  constexpr int kind = (sizeof(T) / 4) | (sizeof(m) == 32 ? 16 : 0);
  return __builtin_ftl_vtoint(kind, &m);
}
template <class T, class A> int popcount(const simd_mask<T, A>& m) {
  if constexpr (__simd_movemask<T, A>) return __builtin_popcount(__simd_mask_bits(m));
  int n = 0;
  for (int i = 0; i < A::size; ++i) n -= m.__v[i];
  return n;
}
template <class T, class A> bool any_of(const simd_mask<T, A>& m) {
  if constexpr (__simd_movemask<T, A>) return __simd_mask_bits(m) != 0;
  return popcount(m) != 0;
}
template <class T, class A> bool none_of(const simd_mask<T, A>& m) { return !any_of(m); }
template <class T, class A> bool all_of(const simd_mask<T, A>& m) {
  if constexpr (__simd_movemask<T, A>) return __simd_mask_bits(m) == (~0u >> (32 - A::size));
  return popcount(m) == A::size;
}
template <class T, class A> bool some_of(const simd_mask<T, A>& m) {
  int n = popcount(m);
  return n != 0 && n != A::size;
}
template <class T, class A> int find_first_set(const simd_mask<T, A>& m) {
  if constexpr (__simd_movemask<T, A>) {
    unsigned bits = __simd_mask_bits(m);
    return bits ? __builtin_ctz(bits) : -1;
  }
  for (int i = 0; i < A::size; ++i) if (m[i]) return i;
  return -1;
}
template <class T, class A> int find_last_set(const simd_mask<T, A>& m) {
  if constexpr (__simd_movemask<T, A>) {
    unsigned bits = __simd_mask_bits(m);
    return bits ? 31 - __builtin_clz(bits) : -1;
  }
  for (int i = A::size - 1; i >= 0; --i) if (m[i]) return i;
  return -1;
}

template <class M, class V> struct const_where_expression {
  M __m;
  const V& __x;
  const_where_expression(const M& m, const V& x) : __m(m), __x(x) {}
  const_where_expression(const const_where_expression&) = delete;
  V operator+() const { return __x; }
  V operator-() const {
    if constexpr (is_same_v<M, bool>) return __m ? -__x : __x;
    else {
      V r = __x;
      for (int i = 0; i < V::size(); ++i) if (__m[i]) r[i] = -__x[i];
      return r;
    }
  }
  V operator~() const {
    if constexpr (is_same_v<M, bool>) return __m ? ~__x : __x;
    else {
      V r = __x;
      for (int i = 0; i < V::size(); ++i) if (__m[i]) r[i] = ~__x[i];
      return r;
    }
  }
  // Only access selected addresses. A partial final vector can end at a page boundary.
  template <class U, class F> requires __simd_memory<V, U, F>
  V copy_from(const U* p, F) const {
    if constexpr (is_same_v<M, bool>) return __m ? V(*p) : __x;
    else {
      V r = __x;
      for (int i = 0; i < V::size(); ++i) if (__m[i]) r[i] = typename V::value_type(p[i]);
      return r;
    }
  }
  template <class U, class F> requires __simd_memory<V, U, F>
  void copy_to(U* p, F) const {
    if constexpr (is_same_v<M, bool>) { if (__m) *p = U(__x); }
    else for (int i = 0; i < V::size(); ++i) if (__m[i]) p[i] = U(__x[i]);
  }
};

template <class M, class V> struct where_expression : const_where_expression<M, V> {
  using base = const_where_expression<M, V>;
  using base::__m;
  where_expression(const M& m, V& x) : base(m, x) {}
  // Only the mutable expression is constructed from a non-const lvalue.
  V& __data() const { return const_cast<V&>(this->__x); }
  void operator=(const V& y) {
    V& x = __data();
    if constexpr (is_same_v<M, bool>) { if (__m) x = y; }
    else {
      using Bits = typename M::__vec;
      if constexpr (sizeof(Bits) == sizeof(typename V::__vec))
        x.__v = (typename V::__vec)(((Bits)y.__v & __m.__v) | ((Bits)x.__v & ~__m.__v));
      else for (int i = 0; i < V::size(); ++i) if (__m[i]) x[i] = y[i];
    }
  }
  void operator=(bool b) requires is_simd_mask_v<V> { *this = V(b); }
  template <class U, class F> requires __simd_memory<V, U, F>
  void copy_from(const U* p, F) {
    V& x = __data();
    if constexpr (is_same_v<M, bool>) { if (__m) x = V(*p); }
    else for (int i = 0; i < V::size(); ++i) if (__m[i]) x[i] = typename V::value_type(p[i]);
  }
  // Inactive divisors, shift counts and signed arithmetic need not be valid.
#define __FTL_WHERE_OP(op) \
  void operator op##=(const V& y) { \
    V& x = __data(); \
    if constexpr (is_same_v<M, bool>) { if (__m) x op##= y; } \
    else for (int i = 0; i < V::size(); ++i) if (__m[i]) x[i] = x[i] op y[i]; \
  }
  __FTL_WHERE_OP(+) __FTL_WHERE_OP(-) __FTL_WHERE_OP(*) __FTL_WHERE_OP(/) __FTL_WHERE_OP(%)
  __FTL_WHERE_OP(&) __FTL_WHERE_OP(|) __FTL_WHERE_OP(^) __FTL_WHERE_OP(<<) __FTL_WHERE_OP(>>)
#undef __FTL_WHERE_OP
  void operator++() { *this += V(1); }
  void operator--() { *this -= V(1); }
  void operator++(int) { ++*this; }
  void operator--(int) { --*this; }
};
template <class V> where_expression<typename V::mask_type, V> where(const typename V::mask_type& m, V& x) { return {m, x}; }
template <class V> const_where_expression<typename V::mask_type, V> where(const typename V::mask_type& m, const V& x) { return {m, x}; }
template <class B, class T> requires (is_same_v<B, bool> && is_arithmetic_v<T>)
where_expression<bool, T> where(B m, T& x) { return {m, x}; }
template <class B, class T> requires (is_same_v<B, bool> && is_arithmetic_v<T>)
const_where_expression<bool, T> where(B m, const T& x) { return {m, x}; }

template <class T, class Op> T __simd_combine(T x, T y, Op& op) {
  if constexpr (requires { op(x, y); }) return op(x, y);
  else {
    using Lane = simd<T, simd_abi::scalar>;
    return op(Lane(x), Lane(y))[0];
  }
}
template <class T, class A, class Op = plus<>> T reduce(const simd<T, A>& x, Op op = {}) {
  T sum = x[0];
  for (int i = 1; i < A::size; ++i) sum = __simd_combine(sum, x[i], op);
  return sum;
}
template <class M, class V, class Op> auto reduce(const const_where_expression<M, V>& w, typename V::value_type init, Op op) {
  for (int i = 0; i < V::size(); ++i) if (w.__m[i]) init = __simd_combine(init, w.__x[i], op);
  return init;
}
template <class M, class V, class Op = plus<>> auto reduce(const const_where_expression<M, V>& w, Op op = {}) {
  using T = typename V::value_type;
  if constexpr (is_same_v<Op, multiplies<>>) return reduce(w, T(1), op);
  else if constexpr (is_same_v<Op, bit_and<>>) return reduce(w, T(-1), op);
  else return reduce(w, T(0), op);
}
#define __FTL_SIMD_MINMAX(fn, identity) \
  template <class T, class A> simd<T, A> fn(simd<T, A> x, const simd<T, A>& y) { \
    for (int i = 0; i < A::size; ++i) x[i] = std::fn(x[i], y[i]); \
    return x; \
  } \
  template <class T, class A> T h##fn(const simd<T, A>& x) { \
    T r = x[0]; \
    for (int i = 1; i < A::size; ++i) r = std::fn(r, x[i]); \
    return r; \
  } \
  template <class M, class V> auto h##fn(const const_where_expression<M, V>& w) { \
    using T = typename V::value_type; \
    T r = identity; \
    for (int i = 0; i < V::size(); ++i) if (w.__m[i]) r = std::fn(r, w.__x[i]); \
    return r; \
  }
__FTL_SIMD_MINMAX(min, numeric_limits<T>::has_infinity ? numeric_limits<T>::infinity() : numeric_limits<T>::max())
__FTL_SIMD_MINMAX(max, numeric_limits<T>::has_infinity ? -numeric_limits<T>::infinity() : numeric_limits<T>::lowest())
#undef __FTL_SIMD_MINMAX
template <class T, class A> pair<simd<T, A>, simd<T, A>> minmax(const simd<T, A>& x, const simd<T, A>& y) {
  return {min(x, y), max(x, y)};
}
template <class T, class A> simd<T, A> clamp(const simd<T, A>& x, const simd<T, A>& lo, const simd<T, A>& hi) {
  return min(max(x, lo), hi);
}

template <class T, class A> simd<T, A> abs(simd<T, A> x) {
  for (int i = 0; i < A::size; ++i) x[i] = std::abs(x[i]);
  return x;
}
#define __FTL_SIMD_MATH(fn) \
  template <class T, class A> requires is_floating_point_v<T> simd<T, A> fn(simd<T, A> x) { \
    for (int i = 0; i < A::size; ++i) { \
      if constexpr (is_same_v<T, float>) x[i] = fn##f(x[i]); \
      else x[i] = std::fn(x[i]); \
    } \
    return x; \
  }
__FTL_SIMD_MATH(sqrt) __FTL_SIMD_MATH(cbrt) __FTL_SIMD_MATH(fabs)
__FTL_SIMD_MATH(floor) __FTL_SIMD_MATH(ceil) __FTL_SIMD_MATH(round) __FTL_SIMD_MATH(trunc)
__FTL_SIMD_MATH(rint) __FTL_SIMD_MATH(nearbyint)
__FTL_SIMD_MATH(exp) __FTL_SIMD_MATH(exp2) __FTL_SIMD_MATH(expm1)
__FTL_SIMD_MATH(log) __FTL_SIMD_MATH(log2) __FTL_SIMD_MATH(log10) __FTL_SIMD_MATH(log1p)
__FTL_SIMD_MATH(logb)
__FTL_SIMD_MATH(sin) __FTL_SIMD_MATH(cos) __FTL_SIMD_MATH(tan)
__FTL_SIMD_MATH(asin) __FTL_SIMD_MATH(acos) __FTL_SIMD_MATH(atan)
__FTL_SIMD_MATH(sinh) __FTL_SIMD_MATH(cosh) __FTL_SIMD_MATH(tanh)
__FTL_SIMD_MATH(asinh) __FTL_SIMD_MATH(acosh) __FTL_SIMD_MATH(atanh)
__FTL_SIMD_MATH(erf) __FTL_SIMD_MATH(erfc) __FTL_SIMD_MATH(tgamma) __FTL_SIMD_MATH(lgamma)
#undef __FTL_SIMD_MATH
#define __FTL_SIMD_MATH2(fn) \
  template <class T, class A> requires is_floating_point_v<T> simd<T, A> fn(simd<T, A> x, const type_identity_t<simd<T, A>>& y) { \
    for (int i = 0; i < A::size; ++i) { \
      if constexpr (is_same_v<T, float>) x[i] = fn##f(x[i], y[i]); \
      else x[i] = std::fn(x[i], y[i]); \
    } \
    return x; \
  } \
  template <class U, class T, class A> requires (__simd_input<U, T> && is_floating_point_v<T>) \
  simd<T, A> fn(U x, const simd<T, A>& y) { return fn(simd<T, A>(x), y); }
__FTL_SIMD_MATH2(pow) __FTL_SIMD_MATH2(hypot) __FTL_SIMD_MATH2(atan2)
__FTL_SIMD_MATH2(fmod) __FTL_SIMD_MATH2(remainder) __FTL_SIMD_MATH2(copysign)
__FTL_SIMD_MATH2(fmin) __FTL_SIMD_MATH2(fmax) __FTL_SIMD_MATH2(fdim) __FTL_SIMD_MATH2(nextafter)
#undef __FTL_SIMD_MATH2
#define __FTL_SIMD_PRED(fn) \
  template <class T, class A> simd_mask<T, A> fn(const simd<T, A>& x) { \
    simd_mask<T, A> r{}; \
    for (int i = 0; i < A::size; ++i) r[i] = __builtin_##fn(x[i]); \
    return r; \
  }
__FTL_SIMD_PRED(isfinite) __FTL_SIMD_PRED(isinf) __FTL_SIMD_PRED(isnan)
__FTL_SIMD_PRED(isnormal) __FTL_SIMD_PRED(signbit)
#undef __FTL_SIMD_PRED
#define __FTL_SIMD_RESULT(fn, R) \
  template <class T, class A> fixed_size_simd<R, A::size> fn(const simd<T, A>& x) { \
    fixed_size_simd<R, A::size> r{}; \
    for (int i = 0; i < A::size; ++i) r[i] = std::fn(x[i]); \
    return r; \
  }
__FTL_SIMD_RESULT(fpclassify, int) __FTL_SIMD_RESULT(ilogb, int)
__FTL_SIMD_RESULT(lrint, long) __FTL_SIMD_RESULT(llrint, long long)
__FTL_SIMD_RESULT(lround, long) __FTL_SIMD_RESULT(llround, long long)
#undef __FTL_SIMD_RESULT
#define __FTL_SIMD_COMPARE(fn) \
  template <class T, class A> simd_mask<T, A> fn(const simd<T, A>& x, const type_identity_t<simd<T, A>>& y) { \
    simd_mask<T, A> r{}; \
    for (int i = 0; i < A::size; ++i) r[i] = __builtin_##fn(x[i], y[i]); \
    return r; \
  } \
  template <class U, class T, class A> requires __simd_input<U, T> \
  simd_mask<T, A> fn(U x, const simd<T, A>& y) { return fn(simd<T, A>(x), y); }
__FTL_SIMD_COMPARE(isgreater) __FTL_SIMD_COMPARE(isgreaterequal) __FTL_SIMD_COMPARE(isless)
__FTL_SIMD_COMPARE(islessequal) __FTL_SIMD_COMPARE(islessgreater) __FTL_SIMD_COMPARE(isunordered)
#undef __FTL_SIMD_COMPARE
#define __FTL_SIMD_SCALE(fn, I) \
  template <class T, class A> simd<T, A> fn(simd<T, A> x, const type_identity_t<fixed_size_simd<I, A::size>>& e) { \
    for (int i = 0; i < A::size; ++i) x[i] = std::fn(x[i], e[i]); \
    return x; \
  }
__FTL_SIMD_SCALE(ldexp, int) __FTL_SIMD_SCALE(scalbn, int) __FTL_SIMD_SCALE(scalbln, long)
#undef __FTL_SIMD_SCALE
template <class T, class A> simd<T, A> frexp(simd<T, A> x, fixed_size_simd<int, A::size>* e) {
  for (int i = 0; i < A::size; ++i) x[i] = std::frexp(x[i], &(*e)[i]);
  return x;
}
template <class T, class A> simd<T, A> modf(simd<T, A> x, simd<T, A>* ip) {
  for (int i = 0; i < A::size; ++i) x[i] = std::modf(x[i], &(*ip)[i]);
  return x;
}
template <class T, class A> simd<T, A> remquo(simd<T, A> x, const simd<T, A>& y, fixed_size_simd<int, A::size>* q) {
  for (int i = 0; i < A::size; ++i) x[i] = std::remquo(x[i], y[i], &(*q)[i]);
  return x;
}
template <class T, class A> simd<T, A> hypot(simd<T, A> x, const type_identity_t<simd<T, A>>& y, const type_identity_t<simd<T, A>>& z) {
  for (int i = 0; i < A::size; ++i) {
    // Infinity takes precedence over NaN in the same lane.
    if (__builtin_isinf(x[i]) || __builtin_isinf(y[i]) || __builtin_isinf(z[i]))
      x[i] = numeric_limits<T>::infinity();
    else if (__builtin_isnan(x[i]) || __builtin_isnan(y[i]) || __builtin_isnan(z[i]))
      x[i] = numeric_limits<T>::quiet_NaN();
    else if constexpr (is_same_v<T, float>) x[i] = std::hypot(double(x[i]), double(y[i]), double(z[i]));
    else x[i] = std::hypot(x[i], y[i], z[i]);
  }
  return x;
}
template <class T, class A> simd<T, A> fma(simd<T, A> x, const type_identity_t<simd<T, A>>& y, const type_identity_t<simd<T, A>>& z) {
  for (int i = 0; i < A::size; ++i) {
    if constexpr (is_same_v<T, float>) x[i] = fmaf(x[i], y[i], z[i]);
    else x[i] = std::fma(x[i], y[i], z[i]);
  }
  return x;
}
#define __FTL_SIMD_MATH3(fn) \
  template <class U, class T, class A> requires __simd_input<U, T> \
  simd<T, A> fn(U x, const simd<T, A>& y, const type_identity_t<simd<T, A>>& z) { return fn(simd<T, A>(x), y, z); } \
  template <class U, class W, class T, class A> requires (__simd_input<U, T> && __simd_input<W, T>) \
  simd<T, A> fn(U x, W y, const simd<T, A>& z) { return fn(simd<T, A>(x), simd<T, A>(y), z); }
__FTL_SIMD_MATH3(hypot) __FTL_SIMD_MATH3(fma)
#undef __FTL_SIMD_MATH3
}
}
