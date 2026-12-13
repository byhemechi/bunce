use std::fmt::{self, Display};

use crate::atom::UnicodePattern;
use crate::combinator::Node;
use crate::compiler::Compiler;
use crate::output::Location;
use crate::parser_set::ParserSet;

/// Error returned when parsing an EBNF grammar fails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EbnfError {
    /// Human-readable description of the syntax error.
    pub message: String,
    /// Byte offset where the error occurred.
    pub location: Location,
    /// 1-based line number where the error occurred.
    pub line: usize,
    /// 1-based column number (in Unicode scalar values) where the error occurred.
    pub column: usize,
}

impl Display for EbnfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "EBNF parse error at {}:{}: {}",
            self.line, self.column, self.message
        )
    }
}

impl std::error::Error for EbnfError {}

/// Error returned by [`compile`] and [`compile_with_entry`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EbnfCompileError<E> {
    /// Parsing the EBNF source failed.
    Parse(EbnfError),
    /// Compiling the parsed [`ParserSet`] with the backend [`Compiler`] failed.
    Compile(E),
}

impl<E: Display> Display for EbnfCompileError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EbnfCompileError::Parse(err) => write!(f, "{err}"),
            EbnfCompileError::Compile(err) => write!(f, "backend compilation failed: {err}"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for EbnfCompileError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            EbnfCompileError::Parse(err) => Some(err),
            EbnfCompileError::Compile(err) => Some(err),
        }
    }
}

/// Parses a W3C / Fluent-style EBNF grammar into a [`ParserSet<String>`].
///
/// The first rule defined in `input` is automatically set as the entry rule.
pub fn parse(input: &str) -> Result<ParserSet<String>, EbnfError> {
    let mut parser = EbnfParser::new(input);
    parser.parse_grammar()
}

/// Parses a W3C / Fluent-style EBNF grammar into a [`ParserSet<String>`] with
/// an explicit entry rule name.
pub fn parse_with_entry(
    input: &str,
    entry: impl Into<String>,
) -> Result<ParserSet<String>, EbnfError> {
    let mut set = parse(input)?;
    set.set_entry(entry.into());
    Ok(set)
}

/// Parses an EBNF grammar and compiles it into a backend [`Program`](crate::Program)
/// using `compiler`.
///
/// The first rule defined in `input` is used as the entry rule.
pub fn compile<C: Compiler<String>>(
    input: &str,
    compiler: &C,
) -> Result<C::Program, EbnfCompileError<C::Error>> {
    let set = parse(input).map_err(EbnfCompileError::Parse)?;
    compiler.compile(set).map_err(EbnfCompileError::Compile)
}

/// Parses an EBNF grammar with an explicit entry rule and compiles it into a
/// backend [`Program`](crate::Program) using `compiler`.
pub fn compile_with_entry<C: Compiler<String>>(
    input: &str,
    entry: impl Into<String>,
    compiler: &C,
) -> Result<C::Program, EbnfCompileError<C::Error>> {
    let set = parse_with_entry(input, entry).map_err(EbnfCompileError::Parse)?;
    compiler.compile(set).map_err(EbnfCompileError::Compile)
}

// ---------------------------------------------------------------------------
// Recursive-descent EBNF parser
// ---------------------------------------------------------------------------

struct EbnfParser<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> EbnfParser<'a> {
    fn new(src: &'a str) -> Self {
        Self { src, pos: 0 }
    }

    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    fn peek(&self) -> Option<char> {
        self.rest().chars().next()
    }

    fn bump(&mut self) -> Option<char> {
        let ch = self.peek()?;
        self.pos += ch.len_utf8();
        Some(ch)
    }

    fn starts_with(&self, pat: &str) -> bool {
        self.rest().starts_with(pat)
    }

    fn error(&self, message: impl Into<String>) -> EbnfError {
        self.error_at(self.pos, message)
    }

    fn error_at(&self, offset: usize, message: impl Into<String>) -> EbnfError {
        let prefix = &self.src[..offset.min(self.src.len())];
        let mut line = 1;
        let mut col = 1;
        for ch in prefix.chars() {
            if ch == '\n' {
                line += 1;
                col = 1;
            } else {
                col += 1;
            }
        }
        EbnfError {
            message: message.into(),
            location: offset,
            line,
            column: col,
        }
    }

    fn skip_ws_and_comments(&mut self) -> Result<(), EbnfError> {
        loop {
            let before = self.pos;
            while let Some(ch) = self.peek() {
                if ch.is_whitespace() {
                    self.bump();
                } else {
                    break;
                }
            }
            if self.starts_with("//") {
                while let Some(ch) = self.bump() {
                    if ch == '\n' {
                        break;
                    }
                }
            } else if self.starts_with("/*") {
                let start = self.pos;
                self.pos += 2;
                let Some(end) = self.rest().find("*/") else {
                    return Err(self.error_at(start, "unterminated block comment '/*'"));
                };
                self.pos += end + 2;
            } else if self.starts_with("(*") {
                let start = self.pos;
                self.pos += 2;
                let Some(end) = self.rest().find("*)") else {
                    return Err(self.error_at(start, "unterminated block comment '(*'"));
                };
                self.pos += end + 2;
            }
            if self.pos == before {
                return Ok(());
            }
        }
    }

    fn parse_grammar(&mut self) -> Result<ParserSet<String>, EbnfError> {
        let mut set = ParserSet::new();
        let mut first_rule: Option<String> = None;

        self.skip_ws_and_comments()?;
        while self.peek().is_some() {
            let silent = if self.peek() == Some('~') {
                self.bump();
                self.skip_ws_and_comments()?;
                true
            } else {
                false
            };

            let name = self.parse_ident()?;
            self.skip_ws_and_comments()?;

            if self.starts_with("::=") {
                self.pos += 3;
            } else if self.starts_with(":=") {
                self.pos += 2;
            } else {
                return Err(self.error(format!(
                    "expected '::=' or ':=' after rule name '{name}'"
                )));
            }

            let mut expr = self.parse_choice()?;
            if silent {
                expr = expr.with_exported(false);
            }

            self.skip_ws_and_comments()?;
            if self.peek() == Some(';') {
                self.bump();
                self.skip_ws_and_comments()?;
            }

            if first_rule.is_none() {
                first_rule = Some(name.clone());
            }
            set.add_rule(name, expr);
        }

        if let Some(entry) = first_rule {
            set.set_entry(entry);
        }

        Ok(set)
    }

    /// Returns `true` if the current position starts a new rule definition
    /// (`[~] Ident ("::=" | ":=")`).
    fn is_rule_def_ahead(&self) -> bool {
        let mut probe = EbnfParser {
            src: self.src,
            pos: self.pos,
        };
        if probe.skip_ws_and_comments().is_err() {
            return false;
        }
        if probe.peek() == Some('~') {
            probe.bump();
            if probe.skip_ws_and_comments().is_err() {
                return false;
            }
        }
        if probe.parse_ident().is_err() {
            return false;
        }
        if probe.skip_ws_and_comments().is_err() {
            return false;
        }
        probe.starts_with("::=") || probe.starts_with(":=")
    }

    fn parse_choice(&mut self) -> Result<Node<String>, EbnfError> {
        let mut branches = vec![self.parse_sequence()?];
        loop {
            self.skip_ws_and_comments()?;
            if self.peek() == Some('|') {
                self.bump();
                branches.push(self.parse_sequence()?);
            } else {
                break;
            }
        }
        Ok(if branches.len() == 1 {
            branches.pop().unwrap()
        } else {
            Node::choice(branches)
        })
    }

    fn parse_sequence(&mut self) -> Result<Node<String>, EbnfError> {
        let mut items = Vec::new();
        loop {
            self.skip_ws_and_comments()?;
            let Some(ch) = self.peek() else {
                break;
            };
            if matches!(ch, '|' | ')' | ';') || self.is_rule_def_ahead() {
                break;
            }
            items.push(self.parse_difference()?);
        }

        if items.is_empty() {
            return Err(self.error("expected expression"));
        }

        Ok(if items.len() == 1 {
            items.pop().unwrap()
        } else {
            Node::sequence(items)
        })
    }

    fn parse_difference(&mut self) -> Result<Node<String>, EbnfError> {
        let base = self.parse_prefix()?;
        let mut exclusions = Vec::new();

        loop {
            self.skip_ws_and_comments()?;
            if self.peek() == Some('-') {
                self.bump();
                exclusions.push(Node::not(self.parse_prefix()?));
            } else {
                break;
            }
        }

        if exclusions.is_empty() {
            Ok(base)
        } else {
            exclusions.push(base);
            Ok(Node::sequence(exclusions))
        }
    }

    fn parse_prefix(&mut self) -> Result<Node<String>, EbnfError> {
        self.skip_ws_and_comments()?;
        match self.peek() {
            Some('~') => {
                self.bump();
                Ok(self.parse_prefix()?.with_exported(false))
            }
            Some('&') => {
                self.bump();
                Ok(Node::and(self.parse_prefix()?))
            }
            Some('!') => {
                self.bump();
                Ok(Node::not(self.parse_prefix()?))
            }
            _ => self.parse_postfix(),
        }
    }

    fn parse_postfix(&mut self) -> Result<Node<String>, EbnfError> {
        let mut node = self.parse_primary()?;
        loop {
            match self.peek() {
                Some('?') => {
                    self.bump();
                    node = Node::optional(node);
                }
                Some('*') => {
                    self.bump();
                    node = Node::zero_or_more(node);
                }
                Some('+') => {
                    self.bump();
                    node = Node::one_or_more(node);
                }
                Some('{') => {
                    let (min, max) = self.parse_repeat_bounds()?;
                    node = Node::repeat(node, min, max);
                }
                _ => break,
            }
        }
        Ok(node)
    }

    fn parse_repeat_bounds(&mut self) -> Result<(usize, Option<usize>), EbnfError> {
        let start = self.pos;
        self.bump(); // '{'
        self.skip_ws_and_comments()?;
        let min = self.parse_usize()?;
        self.skip_ws_and_comments()?;

        let max = if self.peek() == Some(',') {
            self.bump();
            self.skip_ws_and_comments()?;
            if self.peek() == Some('}') {
                None
            } else {
                let m = self.parse_usize()?;
                self.skip_ws_and_comments()?;
                Some(m)
            }
        } else {
            Some(min)
        };

        if self.peek() != Some('}') {
            return Err(self.error_at(start, "expected '}' to close repetition bounds"));
        }
        self.bump();
        Ok((min, max))
    }

    fn parse_usize(&mut self) -> Result<usize, EbnfError> {
        let start = self.pos;
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.bump();
        }
        if self.pos == start {
            return Err(self.error("expected non-negative integer"));
        }
        self.src[start..self.pos]
            .parse::<usize>()
            .map_err(|_| self.error_at(start, "integer overflow in repetition bound"))
    }

    fn parse_primary(&mut self) -> Result<Node<String>, EbnfError> {
        self.skip_ws_and_comments()?;
        let Some(ch) = self.peek() else {
            return Err(self.error("unexpected end of input"));
        };

        match ch {
            '(' => {
                let start = self.pos;
                self.bump();
                let inner = self.parse_choice()?;
                self.skip_ws_and_comments()?;
                if self.peek() != Some(')') {
                    return Err(self.error_at(start, "unclosed '(' group"));
                }
                self.bump();
                Ok(inner)
            }
            '"' | '\'' => self.parse_string_literal(ch),
            '[' => self.parse_char_class(),
            '/' => self.parse_regex_literal(),
            '#' => self.parse_hex_char_literal(),
            '.' => {
                self.bump();
                Ok(Node::unicode(UnicodePattern::Any))
            }
            'ε' => {
                self.bump();
                Ok(Node::empty())
            }
            c if is_ident_start(c) => {
                let ident = self.parse_ident()?;
                match ident.as_str() {
                    "EOF" => Ok(Node::eof()),
                    "EMPTY" => Ok(Node::empty()),
                    _ => Ok(Node::rule_ref(ident)),
                }
            }
            other => Err(self.error(format!("unexpected character '{other}'"))),
        }
    }

    fn parse_ident(&mut self) -> Result<String, EbnfError> {
        let start = self.pos;
        match self.peek() {
            Some(c) if is_ident_start(c) => {
                self.bump();
            }
            _ => return Err(self.error("expected rule identifier")),
        }
        while let Some(c) = self.peek() {
            if is_ident_continue(c) {
                self.bump();
            } else {
                break;
            }
        }
        Ok(self.src[start..self.pos].to_owned())
    }

    fn parse_string_literal(&mut self, quote: char) -> Result<Node<String>, EbnfError> {
        let start = self.pos;
        self.bump(); // opening quote
        let mut s = String::new();

        loop {
            match self.bump() {
                Some(c) if c == quote => break,
                Some('\\') => s.push(self.parse_escape()?),
                Some(c) => s.push(c),
                None => {
                    return Err(self.error_at(start, "unterminated string literal"));
                }
            }
        }

        let mut chars = s.chars();
        match (chars.next(), chars.next()) {
            (None, _) => Ok(Node::empty()),
            (Some(c), None) => Ok(Node::unicode(UnicodePattern::Char(c))),
            _ => Ok(Node::unicode(UnicodePattern::Str(s))),
        }
    }

    fn parse_hex_char_literal(&mut self) -> Result<Node<String>, EbnfError> {
        let start = self.pos;
        self.bump(); // '#'
        if !matches!(self.bump(), Some('x' | 'X')) {
            return Err(self.error_at(start, "expected '#x' hex character literal"));
        }
        let hex_start = self.pos;
        while self.peek().is_some_and(|c| c.is_ascii_hexdigit()) {
            self.bump();
        }
        if self.pos == hex_start {
            return Err(self.error_at(start, "expected hex digits after '#x'"));
        }
        let ch = parse_hex_scalar(&self.src[hex_start..self.pos])
            .ok_or_else(|| self.error_at(start, "invalid Unicode scalar value in '#x' literal"))?;
        Ok(Node::unicode(UnicodePattern::Char(ch)))
    }

    fn parse_escape(&mut self) -> Result<char, EbnfError> {
        let start = self.pos;
        match self.bump() {
            Some('n') => Ok('\n'),
            Some('r') => Ok('\r'),
            Some('t') => Ok('\t'),
            Some('0') => Ok('\0'),
            Some('\\') => Ok('\\'),
            Some('"') => Ok('"'),
            Some('\'') => Ok('\''),
            Some('/') => Ok('/'),
            Some('[') => Ok('['),
            Some(']') => Ok(']'),
            Some('-') => Ok('-'),
            Some('^') => Ok('^'),
            Some('x') => self.parse_fixed_hex_escape(2, start),
            Some('u') => {
                if self.peek() == Some('{') {
                    self.bump();
                    let hex_start = self.pos;
                    while self.peek().is_some_and(|c| c.is_ascii_hexdigit()) {
                        self.bump();
                    }
                    let hex = &self.src[hex_start..self.pos];
                    if self.bump() != Some('}') || hex.is_empty() {
                        return Err(self.error_at(start, "invalid '\\u{...}' Unicode escape"));
                    }
                    parse_hex_scalar(hex)
                        .ok_or_else(|| self.error_at(start, "invalid Unicode scalar value"))
                } else {
                    self.parse_fixed_hex_escape(4, start)
                }
            }
            Some('U') => self.parse_fixed_hex_escape(8, start),
            Some(other) => Err(self.error_at(start, format!("unknown escape '\\{other}'"))),
            None => Err(self.error_at(start, "unexpected end of input in escape sequence")),
        }
    }

    fn parse_fixed_hex_escape(&mut self, digits: usize, start: usize) -> Result<char, EbnfError> {
        let hex_start = self.pos;
        for _ in 0..digits {
            match self.bump() {
                Some(c) if c.is_ascii_hexdigit() => {}
                _ => {
                    return Err(self.error_at(
                        start,
                        format!("expected {digits} hex digits in escape sequence"),
                    ));
                }
            }
        }
        parse_hex_scalar(&self.src[hex_start..self.pos])
            .ok_or_else(|| self.error_at(start, "invalid Unicode scalar value in escape"))
    }

    fn parse_char_class(&mut self) -> Result<Node<String>, EbnfError> {
        let start = self.pos;
        self.bump(); // '['

        let negated = if self.peek() == Some('^') {
            self.bump();
            true
        } else {
            false
        };

        let mut branches: Vec<Node<String>> = Vec::new();
        let mut singles: Vec<char> = Vec::new();

        loop {
            match self.peek() {
                None => return Err(self.error_at(start, "unterminated character class '['")),
                Some(']') => {
                    self.bump();
                    break;
                }
                _ => {
                    let first = self.parse_class_char()?;
                    if self.peek() == Some('-') && !self.starts_with("-]") {
                        self.bump(); // '-'
                        let last = self.parse_class_char()?;
                        if first > last {
                            return Err(self.error_at(
                                start,
                                format!("empty character range '{first}'..='{last}'"),
                            ));
                        }
                        branches.push(Node::unicode(UnicodePattern::Range(first..=last)));
                    } else {
                        singles.push(first);
                    }
                }
            }
        }

        if singles.len() == 1 {
            branches.push(Node::unicode(UnicodePattern::Char(singles[0])));
        } else if !singles.is_empty() {
            branches.push(Node::unicode(UnicodePattern::OneOf(singles)));
        }

        if branches.is_empty() {
            return Err(self.error_at(start, "empty character class '[]'"));
        }

        let positive = if branches.len() == 1 {
            branches.pop().unwrap()
        } else {
            Node::choice(branches)
        };

        if negated {
            Ok(Node::sequence(vec![
                Node::not(positive),
                Node::unicode(UnicodePattern::Any),
            ]))
        } else {
            Ok(positive)
        }
    }

    fn parse_class_char(&mut self) -> Result<char, EbnfError> {
        match self.bump() {
            Some('\\') => self.parse_escape(),
            Some(c) => Ok(c),
            None => Err(self.error("unexpected end of input in character class")),
        }
    }

    fn parse_regex_literal(&mut self) -> Result<Node<String>, EbnfError> {
        let start = self.pos;
        self.bump(); // opening '/'
        let node = self.parse_regex_choice()?;
        if self.peek() != Some('/') {
            return Err(self.error_at(start, "unterminated regex literal '/'"));
        }
        self.bump();
        Ok(node)
    }

    fn parse_regex_choice(&mut self) -> Result<Node<String>, EbnfError> {
        let mut branches = vec![self.parse_regex_sequence()?];
        while self.peek() == Some('|') {
            self.bump();
            branches.push(self.parse_regex_sequence()?);
        }
        Ok(if branches.len() == 1 {
            branches.pop().unwrap()
        } else {
            Node::choice(branches)
        })
    }

    fn parse_regex_sequence(&mut self) -> Result<Node<String>, EbnfError> {
        let mut items = Vec::new();
        while let Some(ch) = self.peek() {
            if matches!(ch, '/' | '|' | ')') {
                break;
            }
            items.push(self.parse_regex_postfix()?);
        }
        Ok(match items.len() {
            0 => Node::empty(),
            1 => items.pop().unwrap(),
            _ => Node::sequence(items),
        })
    }

    fn parse_regex_postfix(&mut self) -> Result<Node<String>, EbnfError> {
        let mut node = self.parse_regex_atom()?;
        loop {
            match self.peek() {
                Some('?') => {
                    self.bump();
                    node = Node::optional(node);
                }
                Some('*') => {
                    self.bump();
                    node = Node::zero_or_more(node);
                }
                Some('+') => {
                    self.bump();
                    node = Node::one_or_more(node);
                }
                Some('{') => {
                    let (min, max) = self.parse_repeat_bounds()?;
                    node = Node::repeat(node, min, max);
                }
                _ => break,
            }
        }
        Ok(node)
    }

    fn parse_regex_atom(&mut self) -> Result<Node<String>, EbnfError> {
        let start = self.pos;
        match self.peek() {
            Some('(') => {
                self.bump();
                let inner = self.parse_regex_choice()?;
                if self.peek() != Some(')') {
                    return Err(self.error_at(start, "unclosed '(' in regex literal"));
                }
                self.bump();
                Ok(inner)
            }
            Some('[') => self.parse_char_class(),
            Some('.') => {
                self.bump();
                Ok(Node::unicode(UnicodePattern::Any))
            }
            Some('\\') => {
                self.bump();
                match self.peek() {
                    Some('d') => {
                        self.bump();
                        Ok(Node::unicode(UnicodePattern::Range('0'..='9')))
                    }
                    Some('s') => {
                        self.bump();
                        Ok(Node::unicode(UnicodePattern::OneOf(vec![
                            ' ', '\t', '\r', '\n',
                        ])))
                    }
                    Some('w') => {
                        self.bump();
                        Ok(Node::choice(vec![
                            Node::unicode(UnicodePattern::Range('a'..='z')),
                            Node::unicode(UnicodePattern::Range('A'..='Z')),
                            Node::unicode(UnicodePattern::Range('0'..='9')),
                            Node::unicode(UnicodePattern::Char('_')),
                        ]))
                    }
                    _ => Ok(Node::unicode(UnicodePattern::Char(self.parse_escape()?))),
                }
            }
            Some(c) => {
                self.bump();
                Ok(Node::unicode(UnicodePattern::Char(c)))
            }
            None => Err(self.error_at(start, "unexpected end of input in regex literal")),
        }
    }
}

fn is_ident_start(c: char) -> bool {
    c.is_ascii_alphabetic() || c == '_'
}

fn is_ident_continue(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

fn parse_hex_scalar(hex: &str) -> Option<char> {
    u32::from_str_radix(hex, 16).ok().and_then(char::from_u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interpreter::InterpreterCompiler;
    use crate::output::ProgramOutput;
    use crate::program::Program;

    #[test]
    fn parses_and_compiles_basic_ebnf_grammar() {
        let grammar = r#"
            // Key-value pairs separated by '='
            Pair ::= Ident ~"=" Value EOF
            Ident ::= [a-zA-Z_][a-zA-Z0-9_]*
            Value ::= /[0-9]{1,4}/ | String
            String ::= ~"\"" (any_char - "\"")* ~"\""
            any_char ::= [\u{0}-\u{10FFFF}]
        "#;

        let program = compile(grammar, &InterpreterCompiler).expect("EBNF should compile");

        let input = r#"count=42"#;
        let tree = program
            .run(input.as_bytes())
            .into_tree()
            .expect("should parse number value");
        let root = tree.root().expect("single root");
        assert_eq!(root.rule().map(String::as_str), Some("Pair"));
        assert_eq!(root.children().len(), 2);
        assert_eq!(root.children()[0].slice_str(input), Some("count"));
        assert_eq!(root.children()[1].slice_str(input), Some("42"));

        let str_input = r#"name="bunce""#;
        let tree = program
            .run(str_input.as_bytes())
            .into_tree()
            .expect("should parse string value");
        let root = tree.root().expect("single root");
        assert_eq!(root.children()[0].slice_str(str_input), Some("name"));
        assert_eq!(root.children()[1].slice_str(str_input), Some("\"bunce\""));
    }

    #[test]
    fn supports_entry_override_and_silent_rules() {
        let grammar = r#"
            ~ws ::= [ \t]+
            greeting ::= "hi" ~ws? word EOF
            word ::= [a-z]+
        "#;

        let program = compile_with_entry(grammar, "greeting", &InterpreterCompiler)
            .expect("explicit entry should compile");

        let tree = program
            .run(b"hi   world")
            .into_tree()
            .expect("should parse");
        let root = tree.root().expect("single root");
        assert_eq!(root.rule().map(String::as_str), Some("greeting"));
        // Only the "hi" token and the `word` rule are exported; `ws` is silent.
        assert_eq!(root.children().len(), 2);
        assert_eq!(root.children()[1].rule().map(String::as_str), Some("word"));
        assert_eq!(root.children()[1].slice_str("hi   world"), Some("world"));
    }

    #[test]
    fn reports_line_and_column_on_syntax_error() {
        let bad = "A ::= \"ok\"\nB ::= (\"unclosed\"";
        let err = parse(bad).unwrap_err();
        assert_eq!(err.line, 2);
        assert_eq!(err.column, 7);
    }

    #[test]
    fn parses_full_fluent_ebnf_and_runs_on_fluent_example() {
        let fluent_ebnf = r####"
            Resource ::= (Entry | ~blank_block | Junk)*
            Entry ::= (Message ~line_end) | (Term ~line_end) | CommentLine
            Message ::= Identifier ~blank_inline? ~"=" ~blank_inline? ((Pattern Attribute*) | (Attribute+))
            Term ::= ~"-" Identifier ~blank_inline? ~"=" ~blank_inline? Pattern Attribute*
            CommentLine ::= ("###" | "##" | "#") (~"\u0020" comment_char*)? ~line_end
            comment_char ::= any_char - line_end
            Junk ::= junk_line (junk_line - "#" - "-" - [a-zA-Z])*
            junk_line ::= /[^\n]*/ ("\u000A" | EOF)
            Attribute ::= ~line_end ~blank? ~"." Identifier ~blank_inline? ~"=" ~blank_inline? Pattern
            Pattern ::= PatternElement+
            PatternElement ::= inline_text | block_text | inline_placeable | block_placeable
            inline_text ::= text_char+
            block_text ::= ~blank_block ~blank_inline indented_char inline_text?
            inline_placeable ::= ~"{" ~blank? (SelectExpression | InlineExpression) ~blank? ~"}"
            block_placeable ::= ~blank_block ~blank_inline? inline_placeable
            InlineExpression ::= StringLiteral | NumberLiteral | FunctionReference
                               | MessageReference | TermReference | VariableReference | inline_placeable
            StringLiteral ::= ~"\"" quoted_char* ~"\""
            NumberLiteral ::= "-"? digits ("." digits)?
            FunctionReference ::= Identifier CallArguments
            MessageReference ::= Identifier AttributeAccessor?
            TermReference ::= ~"-" Identifier AttributeAccessor? CallArguments?
            VariableReference ::= ~"$" Identifier
            AttributeAccessor ::= ~"." Identifier
            CallArguments ::= ~blank? ~"(" ~blank? argument_list ~blank? ~")"
            argument_list ::= (Argument ~blank? ~"," ~blank?)* Argument?
            Argument ::= NamedArgument | InlineExpression
            NamedArgument ::= Identifier ~blank? ~":" ~blank? (StringLiteral | NumberLiteral)
            SelectExpression ::= InlineExpression ~blank? ~"->" ~blank_inline? variant_list
            variant_list ::= Variant* DefaultVariant Variant* ~line_end
            Variant ::= ~line_end ~blank? VariantKey ~blank_inline? Pattern
            DefaultVariant ::= ~line_end ~blank? ~"*" VariantKey ~blank_inline? Pattern
            VariantKey ::= ~"[" ~blank? (NumberLiteral | Identifier) ~blank? ~"]"
            Identifier ::= [a-zA-Z] [a-zA-Z0-9_-]*
            any_char ::= [\u{0}-\u{10FFFF}]
            ~special_text_char ::= [{}]
            text_char ::= any_char - special_text_char - line_end
            indented_char ::= text_char - "[" - "*" - "."
            ~special_quoted_char ::= ["\\]
            special_escape ::= ~"\\" special_quoted_char
            unicode_escape ::= (~"\\u" /[0-9a-fA-F]{4}/) | (~"\\U" /[0-9a-fA-F]{6}/)
            quoted_char ::= (any_char - special_quoted_char - line_end) | special_escape | unicode_escape
            digits ::= [0-9]+
            ~blank_inline ::= "\u0020"+
            ~line_end ::= "\u000D\u000A" | "\u000A" | EOF
            ~blank_block ::= (~blank_inline? ~line_end)+
            ~blank ::= (~blank_inline | ~line_end)+
        "####;

        let input = include_str!("../tests/fluent_example.ftl");

        let interp = compile(fluent_ebnf, &InterpreterCompiler).expect("Fluent EBNF compiles");
        let tree = interp
            .run(input.as_bytes())
            .into_tree()
            .expect("Fluent example parses cleanly");

        let root = tree.root().expect("single Resource root");
        assert_eq!(root.rule().map(String::as_str), Some("Resource"));
        assert_eq!(root.children().len(), 4);
        assert_eq!(
            root.children()[1].children()[0].children()[0].slice_str(input),
            Some("hello-user")
        );
        assert_eq!(
            root.children()[3].children()[0].children()[0].slice_str(input),
            Some("shared-photos")
        );

        #[cfg(feature = "cranelift")]
        {
            let jit = compile(fluent_ebnf, &crate::jit::JitCompiler::new())
                .expect("Fluent EBNF JIT-compiles");
            let jit_tree = jit
                .run(input.as_bytes())
                .into_tree()
                .expect("JIT parses cleanly");
            assert_eq!(jit_tree, tree);
        }
    }
}
