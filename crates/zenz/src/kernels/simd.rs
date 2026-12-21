#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use std::sync::OnceLock;

/// Preference order for x86 kernels. AVX-VNNI and AVX-512 are independent
/// features, so a requested cap must also be checked against CPUID.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum SimdLevel {
    /// Portable Rust only. x86-64 CPUs all have SSE2, so only
    /// `SWEET_ZENZ_SIMD=generic` picks this there.
    Generic,
    /// SSE2, which every x86-64 CPU has (x86-64-v1).
    Sse2,
    /// SSSE3 without SSE4.1. Keep SSE2's full signed activation range.
    Ssse3,
    /// SSSE3 and SSE4.1, for CPUs without AVX such as Nehalem.
    Sse41,
    /// The SSE4.1 kernels in VEX encoding, with 256-bit float steps, for
    /// CPUs with AVX but not AVX2 such as Sandy Bridge and Ivy Bridge.
    Avx,
    Avx2Fma,
    Avx512Bw,
    AvxVnni,
    Avx512Vnni,
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl SimdLevel {
    fn detect() -> Self {
        use std::arch::is_x86_feature_detected as has;
        let avx2_fma = has!("avx2") && has!("fma");
        #[cfg(target_arch = "x86_64")]
        if avx2_fma && has!("avx512f") && has!("avx512bw") && has!("avx512vl") && has!("avx512vnni")
        {
            return Self::Avx512Vnni;
        }
        if avx2_fma && has!("avxvnni") {
            Self::AvxVnni
        } else if cfg!(target_arch = "x86_64") && avx2_fma && has!("avx512f") && has!("avx512bw") {
            Self::Avx512Bw
        } else if avx2_fma {
            Self::Avx2Fma
        } else if has!("ssse3") && has!("sse4.1") && has!("avx") {
            Self::Avx
        } else if has!("ssse3") && has!("sse4.1") {
            Self::Sse41
        } else if cfg!(target_arch = "x86_64") && has!("ssse3") {
            Self::Ssse3
        } else if has!("sse2") {
            Self::Sse2
        } else {
            Self::Generic
        }
    }

    fn from_name(name: &str) -> Option<Self> {
        Some(match name.trim().to_ascii_lowercase().as_str() {
            "generic" | "scalar" => Self::Generic,
            "sse2" => Self::Sse2,
            "ssse3" => Self::Ssse3,
            "sse" | "sse4.1" | "sse41" => Self::Sse41,
            "avx" => Self::Avx,
            "avx2" => Self::Avx2Fma,
            "avx512bw" | "avx512-bw" => Self::Avx512Bw,
            "avxvnni" | "avx-vnni" => Self::AvxVnni,
            "avx512" | "avx512vnni" | "avx512-vnni" => Self::Avx512Vnni,
            _ => return None,
        })
    }
}

/// The newest instruction set this CPU has. `SWEET_ZENZ_SIMD` (`generic`,
/// `sse2`, `ssse3`, `sse`, `avx`, `avx2`, `avx512bw`, `avxvnni`, `avx512`) can lower it to test the
/// kernels older CPUs use; it never raises it above what the CPU has.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
pub(crate) fn simd_level() -> SimdLevel {
    static LEVEL: OnceLock<SimdLevel> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        let detected = SimdLevel::detect();
        std::env::var("SWEET_ZENZ_SIMD")
            .ok()
            .and_then(|name| SimdLevel::from_name(&name))
            .map_or(detected, |cap| match cap.min(detected) {
                SimdLevel::AvxVnni if !std::arch::is_x86_feature_detected!("avxvnni") => {
                    SimdLevel::Avx2Fma
                }
                SimdLevel::Avx512Bw
                    if !cfg!(target_arch = "x86_64")
                        || !std::arch::is_x86_feature_detected!("avx512f")
                        || !std::arch::is_x86_feature_detected!("avx512bw") =>
                {
                    SimdLevel::Avx2Fma
                }
                level => level,
            })
    })
}

#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn has_avx512vnni() -> bool {
    simd_level() >= SimdLevel::Avx512Vnni
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
pub(crate) fn has_avxvnni() -> bool {
    simd_level() >= SimdLevel::AvxVnni && std::arch::is_x86_feature_detected!("avxvnni")
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
pub(crate) fn has_avx2_fma() -> bool {
    simd_level() >= SimdLevel::Avx2Fma
}

/// SSE2 without AVX2: the 128-bit float helpers and the `pmaddwd` matmul
/// (x86-64 only).
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn has_sse2() -> bool {
    simd_level() >= SimdLevel::Sse2
}

/// SSSE3 and SSE4.1 without AVX2: the `pmaddubsw` matmul (x86-64 only).
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn has_sse41() -> bool {
    simd_level() >= SimdLevel::Sse41
}

/// AVX without AVX2: the 128-bit kernels in VEX encoding (x86-64 only).
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn has_avx() -> bool {
    simd_level() >= SimdLevel::Avx
}

/// Activation quantization range: on AVX2+FMA CPUs without VNNI, using
/// `[-63, 63]` guarantees two `vpmaddubsw` products (`<= 2 * 2 * 63 * 127 = 32,004`)
/// fit in signed 16-bit without saturating, halving `vpmaddwd` and `vpaddd`
/// instructions in the matmul inner loop. The SSE4.1 kernels use the same
/// range to add 64 and multiply the activations as unsigned bytes.
#[inline]
pub(crate) fn activation_qmax() -> u8 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        static QMAX: OnceLock<u8> = OnceLock::new();
        *QMAX.get_or_init(|| {
            #[cfg(target_arch = "x86_64")]
            let narrow = has_sse41() && !has_avx512vnni() && !has_avxvnni();
            #[cfg(target_arch = "x86")]
            let narrow = has_avx2_fma() && !has_avxvnni();
            if narrow { 63 } else { 127 }
        })
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        127
    }
}
