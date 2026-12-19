//! Text -> AST parser for a target formula (functional mode).
//!
//! Accepts the surface syntax the dashboard renders: numbers, `n`,
//! parentheses, the binary operators `+ - * / mod ^` and the function
//! names of [`crate::nodes::UnaryFn`]. Precedence is the usual one;
//! `^` binds tighter than unary minus and is right-associative.

use crate::nodes::{BinOpKind, Node, UnaryFn};

/// Deepest recursion the parser accepts, the same order as the JSON AST
/// cap in `nodes.rs`: a hostile target string cannot overflow the stack.
pub const MAX_PARSE_DEPTH: usize = 64;

/// Parse `text` into a formula tree.
///
/// # Errors
/// Returns the offending position when the text is not a formula.
pub fn parse_formula(text: &str) -> Result<Node, String> {
    let chars: Vec<char> = text.chars().filter(|c| !c.is_whitespace()).collect();
    let mut p = Parser { s: &chars, i: 0, depth: 0 };
    let node = p.expr()?;
    if p.i != p.s.len() {
        return Err(format!("unexpected '{}' at position {}", p.s[p.i], p.i));
    }
    Ok(node)
}

struct Parser<'a> {
    s: &'a [char],
    i: usize,
    /// Recursion depth: every nesting cycle (parentheses, unary chains)
    /// passes through [`Self::unary`], which is where the cap is checked.
    depth: usize,
}

impl Parser<'_> {
    fn peek(&self) -> Option<char> {
        self.s.get(self.i).copied()
    }

    fn eat(&mut self, c: char) -> bool {
        if self.peek() == Some(c) {
            self.i += 1;
            return true;
        }
        false
    }

    fn expr(&mut self) -> Result<Node, String> {
        // `mod` shares the + - level (the renderer's precedence table).
        let mut node = self.term()?;
        loop {
            if self.eat('+') {
                node = Node::binop(BinOpKind::Add, node, self.term()?);
            } else if self.eat('-') {
                node = Node::binop(BinOpKind::Sub, node, self.term()?);
            } else if self.starts_word("mod") {
                self.i += 3;
                node = Node::binop(BinOpKind::Mod, node, self.term()?);
            } else {
                return Ok(node);
            }
        }
    }

    fn term(&mut self) -> Result<Node, String> {
        let mut node = self.unary()?;
        loop {
            if self.eat('*') {
                node = Node::binop(BinOpKind::Mul, node, self.unary()?);
            } else if self.eat('/') {
                node = Node::binop(BinOpKind::Div, node, self.unary()?);
            } else {
                return Ok(node);
            }
        }
    }

    fn unary(&mut self) -> Result<Node, String> {
        self.depth += 1;
        if self.depth > MAX_PARSE_DEPTH {
            return Err(format!("the formula is nested deeper than {MAX_PARSE_DEPTH}"));
        }
        let node = self.unary_inner();
        self.depth -= 1;
        node
    }

    fn unary_inner(&mut self) -> Result<Node, String> {
        if self.peek() == Some('-') {
            // A signed number literal binds as one value: -0.5 ^ 0 is
            // (-0.5)^0, matching how the renderer prints negative bases.
            if self.s.get(self.i + 1).is_some_and(|c| c.is_ascii_digit() || *c == '.') {
                self.i += 1;
                let number = self.number()?;
                let Node::Const(v) = number else { unreachable!("number() is a constant") };
                return self.power_tail(Node::Const(-v));
            }
            self.i += 1;
            return Ok(Node::Neg(Box::new(self.unary()?)));
        }
        if self.eat('+') {
            return self.unary();
        }
        self.power()
    }

    fn power(&mut self) -> Result<Node, String> {
        let base = self.primary()?;
        self.power_tail(base)
    }

    fn power_tail(&mut self, base: Node) -> Result<Node, String> {
        if self.eat('^') {
            // right-associative and tighter than unary minus
            return Ok(Node::binop(BinOpKind::Pow, base, self.unary()?));
        }
        Ok(base)
    }

    fn starts_word(&self, word: &str) -> bool {
        let rest: String = self.s[self.i..].iter().take(word.len()).collect();
        rest == word
    }

    fn primary(&mut self) -> Result<Node, String> {
        let mut node = self.atom()?;
        // postfix factorial binds tightest: n!^2 is (n!)^2
        while self.eat('!') {
            node = Node::UnOp(UnaryFn::Fact, Box::new(node));
        }
        Ok(node)
    }

    fn atom(&mut self) -> Result<Node, String> {
        match self.peek() {
            Some('(') => {
                self.i += 1;
                let node = self.expr()?;
                if !self.eat(')') {
                    return Err(format!("missing ')' at position {}", self.i));
                }
                Ok(node)
            }
            Some('n') => {
                self.i += 1;
                Ok(Node::Var)
            }
            Some(c) if c.is_ascii_digit() || c == '.' => self.number(),
            Some(c) if c.is_ascii_alphabetic() => {
                let start = self.i;
                while self.peek().is_some_and(|c| c.is_ascii_alphabetic()) {
                    self.i += 1;
                }
                let name: String = self.s[start..self.i].iter().collect();
                let Some(f) = UnaryFn::from_str_opt(&name) else {
                    return Err(format!("unknown name '{name}' at position {start}"));
                };
                if !self.eat('(') {
                    return Err(format!("'{name}' needs parentheses at position {}", self.i));
                }
                let child = self.expr()?;
                if !self.eat(')') {
                    return Err(format!("missing ')' at position {}", self.i));
                }
                Ok(Node::UnOp(f, Box::new(child)))
            }
            Some(c) => Err(format!("unexpected '{c}' at position {}", self.i)),
            None => Err("unexpected end of formula".to_string()),
        }
    }

    fn number(&mut self) -> Result<Node, String> {
        let start = self.i;
        while self.peek().is_some_and(|c| c.is_ascii_digit() || c == '.') {
            self.i += 1;
        }
        let text: String = self.s[start..self.i].iter().collect();
        text.parse::<f64>()
            .map(Node::Const)
            .map_err(|_| format!("bad number '{text}' at position {start}"))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)] // assertions in tests
mod tests {
    use super::*;
    use crate::grammar::{BINARY_OPS, StdRng, random_tree};
    use crate::nodes::UnaryFn;

    #[test]
    fn deep_nesting_is_an_error_not_a_stack_overflow() {
        // Thousands of parentheses used to recurse without a limit.
        let deep = format!("{}n{}", "(".repeat(10_000), ")".repeat(10_000));
        assert!(parse_formula(&deep).is_err());
        let minuses = format!("{}n", "-".repeat(10_000));
        assert!(parse_formula(&minuses).is_err());
        // Just below the cap still parses.
        let ok = format!("{}n{}", "(".repeat(MAX_PARSE_DEPTH - 1), ")".repeat(MAX_PARSE_DEPTH - 1));
        assert_eq!(parse_formula(&ok).unwrap(), Node::Var);
    }

    #[test]
    fn parses_the_common_shapes() {
        assert_eq!(parse_formula("sin(n)").unwrap(), Node::UnOp(UnaryFn::Sin, Box::new(Node::Var)));
        let tree = parse_formula("n^2 + 1").unwrap();
        assert_eq!(tree.to_text(), "n ^ 2 + 1");
        let golden = parse_formula("(1 + sqrt(5)) / 2").unwrap();
        assert_eq!(golden.to_text(), "(1 + sqrt(5)) / 2");
        assert_eq!(parse_formula("n mod 3").unwrap().to_text(), "n mod 3");
    }

    #[test]
    fn minus_binds_looser_than_power() {
        assert_eq!(parse_formula("-n^2").unwrap().to_text(), "-n ^ 2");
        assert_eq!(parse_formula("2^3^2").unwrap().to_text(), "2 ^ (3 ^ 2)");
        assert_eq!(parse_formula("2*-n").unwrap().to_text(), "2 * -n");
    }

    #[test]
    fn rejects_garbage() {
        assert!(parse_formula("n +").is_err());
        assert!(parse_formula("(n").is_err());
        assert!(parse_formula("foo(n)").is_err());
        assert!(parse_formula("1.2.3").is_err());
    }

    /// The renderer leaves some children unparenthesized (`(x^2)^-2`
    /// prints as `x ^ 2 ^ -2`, `(n+n) mod n` as `n + n mod n`), so those
    /// trees cannot round-trip by structure.
    fn ambiguous_power(node: &Node) -> bool {
        match node {
            Node::BinOp(BinOpKind::Pow, l, _) if matches!(**l, Node::BinOp(BinOpKind::Pow, ..)) => {
                true
            }
            Node::BinOp(BinOpKind::Mod, l, _)
                if matches!(**l, Node::BinOp(BinOpKind::Add | BinOpKind::Sub, ..)) =>
            {
                true
            }
            Node::BinOp(_, l, r) => ambiguous_power(l) || ambiguous_power(r),
            Node::If(c, t, o) => ambiguous_power(c) || ambiguous_power(t) || ambiguous_power(o),
            Node::Neg(c) | Node::UnOp(_, c) => ambiguous_power(c),
            _ => false,
        }
    }

    #[test]
    fn round_trips_rendered_trees() {
        let mut rng = StdRng::new(42);
        let mut checked = 0;
        for i in 0..300 {
            let tree = random_tree(
                &mut rng,
                2 + i % 4,
                i % 2 == 0,
                &BINARY_OPS,
                &UnaryFn::ALL,
                &[],
                false,
                false,
                false,
                false,
            );
            if ambiguous_power(&tree) {
                continue;
            }
            checked += 1;
            let reparsed = parse_formula(&tree.to_text()).unwrap();
            // The renderer normalizes some shapes (n - -9 prints as n + 9)
            // and leaves nested powers unparenthesized, so equivalence is by
            // values on the integer domain the app evaluates.
            for n in [-2.0, -1.0, 1.0, 2.0, 3.0, 4.0, 5.0] {
                assert_eq!(
                    crate::evaluator::evaluate(&tree, n),
                    crate::evaluator::evaluate(&reparsed, n),
                    "round trip failed for {}: {tree:?} vs {reparsed:?}",
                    tree.to_text()
                );
            }
        }
        assert!(checked > 100, "too many trees skipped as ambiguous ({checked})");
    }
}
