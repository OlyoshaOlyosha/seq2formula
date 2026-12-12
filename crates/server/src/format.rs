//! Number formatting shared with the Python server.

/// Python's `str.format` `%g`-style shortest text: `{:g}` keeps six
/// significant digits and drops trailing zeros.
///
/// Matches `f"{value:g}"` for the finite values the server formats
/// (sequence keys); non-finite values keep Python's `inf`/`nan` spelling.
#[must_use]
pub fn num_text(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_string();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf".into() } else { "-inf".into() };
    }
    // Rust has no `{:g}`; six significant digits, then `%g`'s notation rule.
    let raw = format!("{value:.5e}");
    let (mantissa, exp) = raw.split_once('e').unwrap_or((raw.as_str(), "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    let negative = mantissa.starts_with('-');
    let sign = if negative { "-" } else { "" };
    let mut m: String =
        mantissa.trim_start_matches('-').trim_end_matches('0').trim_end_matches('.').to_string();
    if m.is_empty() {
        m = "0".to_string();
    }
    if (-4..6).contains(&exp) {
        // fixed notation
        let digits: String = m.replace('.', "");
        let point = exp + 1;
        let body = if point <= 0 {
            format!("0.{}{}", "0".repeat((-point) as usize), digits)
        } else if (point as usize) >= digits.len() {
            format!("{}{}", digits, "0".repeat(point as usize - digits.len()))
        } else {
            format!("{}.{}", &digits[..point as usize], &digits[point as usize..])
        };
        format!("{sign}{body}")
    } else {
        // exponent notation: 1.5e+07
        format!("{sign}{m}e{exp:+03}")
    }
}

#[cfg(test)]
mod tests {
    use super::num_text;

    #[test]
    fn matches_python_g() {
        // Values taken from Python: f"{v:g}"
        let cases = [
            (1.0, "1"),
            (1.5, "1.5"),
            (0.5, "0.5"),
            (0.0, "0"),
            (-0.0, "-0"),
            (-1.5, "-1.5"),
            (2.0, "2"),
            (100_000.0, "100000"),
            (1_000_000.0, "1e+06"),
            (1_234_567.0, "1.23457e+06"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (123_456.0, "123456"),
            (1.0 / 3.0, "0.333333"),
            (2.0f64.powi(20), "1.04858e+06"),
            (9.876_543_21, "9.87654"),
        ];
        for (v, want) in cases {
            assert_eq!(num_text(v), want, "num_text({v})");
        }
    }
}
