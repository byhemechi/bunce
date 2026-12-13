use std::fmt::{self, Display};
use std::hash::Hash;
use std::vec::IntoIter;

use crate::atom::{Atom, BytePattern, UnicodePattern};
use crate::combinator::{Combinator, Node};
use crate::compiler::Compiler;
use crate::output::{Event, Location, ProgramOutput, Span};
use crate::parser_set::{ParserSet, ValidationError};
use crate::program::Program;

/// Errors returned when constructing an [`Interpreter`] from a [`ParserSet`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompileError<N: Display + Hash> {
    /// The [`ParserSet`] does not have an entry rule configured.
    NoEntry,
    /// The [`ParserSet`] failed grammar validation.
    Validation(Vec<ValidationError<N>>),
}

impl<N: Display + Hash> Display for CompileError<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CompileError::NoEntry => write!(f, "parser set has no entry rule configured"),
            CompileError::Validation(errors) => {
                write!(f, "parser set validation failed with {} error(s)", errors.len())
            }
        }
    }
}

impl<N: Display + Hash + fmt::Debug> std::error::Error for CompileError<N> {}

/// Runtime parse error yielded by [`InterpreterOutput`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    /// Furthest byte offset reached before parsing failed.
    pub location: Location,
    /// Human-readable expected label(s) recorded at `location`, if any [`Combinator::Label`] failed there.
    pub expected: Vec<String>,
}

impl Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.expected.is_empty() {
            write!(f, "parse failed at byte offset {}", self.location)
        } else {
            write!(
                f,
                "parse failed at byte offset {}: expected {}",
                self.location,
                self.expected.join(", ")
            )
        }
    }
}

impl std::error::Error for ParseError {}

/// A backtracking PEG interpreter backend implementing [`Program`].
#[derive(Debug, Clone)]
pub struct Interpreter<N: Display + Hash> {
    parser: ParserSet<N>,
    entry: N,
}

impl<N: Display + Hash> Interpreter<N> {
    /// Returns the underlying [`ParserSet`].
    pub fn parser(&self) -> &ParserSet<N> {
        &self.parser
    }

    /// Returns the entry rule name.
    pub fn entry(&self) -> &N {
        &self.entry
    }
}

/// Iterator of span and enter/exit [`Event`]s produced by [`Interpreter::run`].
#[derive(Debug)]
pub struct InterpreterOutput<N: Display + Hash> {
    events: IntoIter<Result<Event<N>, ParseError>>,
}

impl<N: Display + Hash> Iterator for InterpreterOutput<N> {
    type Item = Result<Event<N>, ParseError>;

    fn next(&mut self) -> Option<Self::Item> {
        self.events.next()
    }
}

impl<N: Display + Hash> ProgramOutput<N> for InterpreterOutput<N> {
    type Error = ParseError;
}

/// Compiler that validates a [`ParserSet`] and constructs an [`Interpreter`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct InterpreterCompiler;

impl InterpreterCompiler {
    /// Creates a new [`InterpreterCompiler`].
    pub const fn new() -> Self {
        Self
    }
}

impl<N: Display + Hash + Eq + Clone> Compiler<N> for InterpreterCompiler {
    type Program = Interpreter<N>;
    type Error = CompileError<N>;

    fn compile(&self, parser: ParserSet<N>) -> Result<Self::Program, Self::Error> {
        parser.validate().map_err(CompileError::Validation)?;
        let entry = parser.entry().cloned().ok_or(CompileError::NoEntry)?;
        Ok(Interpreter { parser, entry })
    }
}

impl<N: Display + Hash + Eq + Clone> Program<N> for Interpreter<N> {
    type Output<'a>
        = InterpreterOutput<N>
    where
        Self: 'a;

    fn run<'a>(&'a self, input: &'a [u8]) -> Self::Output<'a> {
        let mut runner = Runner {
            parser: &self.parser,
            input,
            events: Vec::new(),
            furthest_error: 0,
            expected: Vec::new(),
            in_negative_lookahead: false,
        };

        let result = runner.eval_rule(&self.entry, 0, true);
        let items = match result {
            Some(_) => runner.events.into_iter().map(Ok).collect(),
            None => vec![Err(ParseError {
                location: runner.furthest_error,
                expected: runner.expected,
            })],
        };

        InterpreterOutput {
            events: items.into_iter(),
        }
    }
}

struct Runner<'a, N: Display + Hash> {
    parser: &'a ParserSet<N>,
    input: &'a [u8],
    events: Vec<Event<N>>,
    furthest_error: Location,
    expected: Vec<String>,
    in_negative_lookahead: bool,
}

impl<'a, N: Display + Hash + Eq + Clone> Runner<'a, N> {
    fn record_failure(&mut self, pos: Location) {
        if !self.in_negative_lookahead && pos > self.furthest_error {
            self.furthest_error = pos;
            self.expected.clear();
        }
    }

    fn record_labeled_failure(&mut self, pos: Location, label: &str) {
        if self.in_negative_lookahead {
            return;
        }
        if pos > self.furthest_error {
            self.furthest_error = pos;
            self.expected.clear();
            self.expected.push(label.to_owned());
        } else if pos == self.furthest_error && !self.expected.iter().any(|l| l == label) {
            self.expected.push(label.to_owned());
        }
    }

    fn eval_rule(&mut self, name: &N, pos: Location, emit: bool) -> Option<Location> {
        let node = self.parser.get_rule(name)?;
        let emit_rule = emit && node.exported;
        let saved_events = self.events.len();

        if emit_rule {
            self.events.push(Event::Enter {
                rule: name.clone(),
                location: pos,
            });
        }

        match self.eval_combinator(&node.kind, pos, emit_rule) {
            Some(end) => {
                if emit_rule {
                    self.events.push(Event::Exit {
                        rule: name.clone(),
                        span: Span::new(pos, end),
                    });
                }
                Some(end)
            }
            None => {
                self.events.truncate(saved_events);
                None
            }
        }
    }

    fn eval_node(&mut self, node: &Node<N>, pos: Location, emit: bool) -> Option<Location> {
        self.eval_combinator(&node.kind, pos, emit && node.exported)
    }

    fn eval_combinator(
        &mut self,
        combinator: &Combinator<N>,
        pos: Location,
        emit: bool,
    ) -> Option<Location> {
        match combinator {
            Combinator::Empty => Some(pos),
            Combinator::Eof => {
                if pos == self.input.len() {
                    Some(pos)
                } else {
                    self.record_failure(pos);
                    None
                }
            }
            Combinator::Atom(atom) => match self.match_atom(atom, pos) {
                Some(end) => {
                    if emit {
                        self.events.push(Event::Token {
                            span: Span::new(pos, end),
                        });
                    }
                    Some(end)
                }
                None => {
                    self.record_failure(pos);
                    None
                }
            },
            Combinator::RuleRef(target) => self.eval_rule(target, pos, emit),
            Combinator::Sequence(children) => {
                let saved_events = self.events.len();
                let mut cursor = pos;
                for child in children {
                    match self.eval_node(child, cursor, emit) {
                        Some(next) => cursor = next,
                        None => {
                            self.events.truncate(saved_events);
                            return None;
                        }
                    }
                }
                Some(cursor)
            }
            Combinator::Choice(branches) => {
                for branch in branches {
                    let saved_events = self.events.len();
                    if let Some(next) = self.eval_node(branch, pos, emit) {
                        return Some(next);
                    }
                    self.events.truncate(saved_events);
                }
                None
            }
            Combinator::Optional(inner) => {
                let saved_events = self.events.len();
                match self.eval_node(inner, pos, emit) {
                    Some(next) => Some(next),
                    None => {
                        self.events.truncate(saved_events);
                        Some(pos)
                    }
                }
            }
            Combinator::ZeroOrMore(inner) => {
                let mut cursor = pos;
                loop {
                    let saved_events = self.events.len();
                    match self.eval_node(inner, cursor, emit) {
                        Some(next) if next > cursor => cursor = next,
                        _ => {
                            self.events.truncate(saved_events);
                            break;
                        }
                    }
                }
                Some(cursor)
            }
            Combinator::OneOrMore(inner) => {
                let saved_first = self.events.len();
                let mut cursor = match self.eval_node(inner, pos, emit) {
                    Some(next) => next,
                    None => {
                        self.events.truncate(saved_first);
                        return None;
                    }
                };
                if cursor > pos {
                    loop {
                        let saved_events = self.events.len();
                        match self.eval_node(inner, cursor, emit) {
                            Some(next) if next > cursor => cursor = next,
                            _ => {
                                self.events.truncate(saved_events);
                                break;
                            }
                        }
                    }
                }
                Some(cursor)
            }
            Combinator::Repeat { node, min, max } => {
                let saved_outer = self.events.len();
                let mut cursor = pos;
                let mut count = 0;

                while count < *min {
                    match self.eval_node(node, cursor, emit) {
                        Some(next) => {
                            cursor = next;
                            count += 1;
                        }
                        None => {
                            self.events.truncate(saved_outer);
                            return None;
                        }
                    }
                }

                while max.is_none_or(|m| count < m) {
                    let saved_iter = self.events.len();
                    match self.eval_node(node, cursor, emit) {
                        Some(next) if next > cursor => {
                            cursor = next;
                            count += 1;
                        }
                        _ => {
                            self.events.truncate(saved_iter);
                            break;
                        }
                    }
                }

                Some(cursor)
            }
            Combinator::And(inner) => {
                let saved_events = self.events.len();
                let matched = self.eval_node(inner, pos, false).is_some();
                self.events.truncate(saved_events);
                if matched { Some(pos) } else { None }
            }
            Combinator::Not(inner) => {
                let saved_events = self.events.len();
                let prev_neg = self.in_negative_lookahead;
                self.in_negative_lookahead = true;
                let matched = self.eval_node(inner, pos, false).is_some();
                self.in_negative_lookahead = prev_neg;
                self.events.truncate(saved_events);
                if matched {
                    self.record_failure(pos);
                    None
                } else {
                    Some(pos)
                }
            }
            Combinator::Eventually(target) => {
                let saved_events = self.events.len();
                let prev_neg = self.in_negative_lookahead;
                self.in_negative_lookahead = true;
                let mut cursor = pos;
                loop {
                    if let Some(end) = self.eval_node(target, cursor, emit) {
                        self.in_negative_lookahead = prev_neg;
                        return Some(end);
                    }
                    self.events.truncate(saved_events);
                    if cursor >= self.input.len() {
                        self.in_negative_lookahead = prev_neg;
                        self.record_failure(pos);
                        return None;
                    }
                    cursor += 1;
                }
            }
            Combinator::RepeatUntil { node, until } => {
                let mut cursor = pos;
                loop {
                    let saved_until = self.events.len();
                    let prev_neg = self.in_negative_lookahead;
                    self.in_negative_lookahead = true;
                    let stop = self.eval_node(until, cursor, false).is_some();
                    self.in_negative_lookahead = prev_neg;
                    self.events.truncate(saved_until);
                    if stop {
                        break;
                    }

                    let saved_iter = self.events.len();
                    match self.eval_node(node, cursor, emit) {
                        Some(next) if next > cursor => cursor = next,
                        _ => {
                            self.events.truncate(saved_iter);
                            break;
                        }
                    }
                }
                Some(cursor)
            }
            Combinator::Recognize(inner) => {
                let end = self.eval_node(inner, pos, false)?;
                if emit {
                    self.events.push(Event::Token {
                        span: Span::new(pos, end),
                    });
                }
                Some(end)
            }
            Combinator::Label { node, label } => match self.eval_node(node, pos, emit) {
                Some(end) => Some(end),
                None => {
                    self.record_labeled_failure(pos, label);
                    None
                }
            },
        }
    }

    fn match_atom(&self, atom: &Atom, pos: Location) -> Option<Location> {
        let rest = self.input.get(pos..)?;
        match atom {
            Atom::RawBytes(pat) => match pat {
                BytePattern::Any => (!rest.is_empty()).then_some(pos + 1),
                BytePattern::Byte(b) => (rest.first() == Some(b)).then_some(pos + 1),
                BytePattern::Bytes(bytes) => {
                    rest.starts_with(bytes).then_some(pos + bytes.len())
                }
                BytePattern::Range(range) => rest
                    .first()
                    .filter(|b| range.contains(b))
                    .map(|_| pos + 1),
                BytePattern::OneOf(bytes) => rest
                    .first()
                    .filter(|b| bytes.contains(b))
                    .map(|_| pos + 1),
                BytePattern::Class(class) => rest
                    .first()
                    .filter(|&&b| class.matches(b))
                    .map(|_| pos + 1),
                BytePattern::Take(count) => (rest.len() >= *count).then_some(pos + *count),
                BytePattern::Run { class, min, max } => {
                    let limit = max.map_or(rest.len(), |m| m.min(rest.len()));
                    let mut count = 0;
                    while count < limit && class.matches(rest[count]) {
                        count += 1;
                    }
                    (count >= *min).then_some(pos + count)
                }
            },
            Atom::Unicode(pat) => match pat {
                UnicodePattern::Any => decode_utf8_char(rest).map(|(_, len)| pos + len),
                UnicodePattern::Char(expected) => decode_utf8_char(rest)
                    .filter(|(c, _)| c == expected)
                    .map(|(_, len)| pos + len),
                UnicodePattern::Str(s) => {
                    rest.starts_with(s.as_bytes()).then_some(pos + s.len())
                }
                UnicodePattern::Range(range) => decode_utf8_char(rest)
                    .filter(|(c, _)| range.contains(c))
                    .map(|(_, len)| pos + len),
                UnicodePattern::OneOf(chars) => decode_utf8_char(rest)
                    .filter(|(c, _)| chars.contains(c))
                    .map(|(_, len)| pos + len),
                UnicodePattern::Class(class) => decode_utf8_char(rest)
                    .filter(|&(c, _)| class.matches(c))
                    .map(|(_, len)| pos + len),
                UnicodePattern::Run { class, min, max } => {
                    let mut offset = 0;
                    let mut count = 0;
                    while max.is_none_or(|m| count < m) {
                        let Some((ch, width)) = decode_utf8_char(&rest[offset..]) else {
                            break;
                        };
                        if !class.matches(ch) {
                            break;
                        }
                        offset += width;
                        count += 1;
                    }
                    (count >= *min).then_some(pos + offset)
                }
            },
        }
    }
}

fn decode_utf8_char(bytes: &[u8]) -> Option<(char, usize)> {
    let first = *bytes.first()?;
    let width = match first {
        0x00..=0x7F => 1,
        0xC2..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF4 => 4,
        _ => return None,
    };
    let slice = bytes.get(..width)?;
    let s = std::str::from_utf8(slice).ok()?;
    let ch = s.chars().next()?;
    Some((ch, width))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interpreter_handles_mixed_raw_bytes_and_unicode_with_silent_nodes() {
        let mut set = ParserSet::with_entry("packet");
        set.add_rule(
            "magic",
            Node::raw_bytes(BytePattern::Bytes(vec![0x89, 0x50])).with_exported(false),
        );
        set.add_rule(
            "tag",
            Node::one_or_more(Node::unicode(UnicodePattern::Range('a'..='z'))),
        );
        set.add_rule(
            "packet",
            Node::sequence(vec![
                Node::rule_ref("magic").with_exported(false),
                Node::unicode(UnicodePattern::Char(':')).with_exported(false),
                Node::rule_ref("tag"),
                Node::eof().with_exported(false),
            ]),
        );

        let interp = set
            .compile_with(&InterpreterCompiler)
            .expect("valid grammar");
        let events: Vec<_> = interp
            .run(b"\x89P:abc")
            .collect::<Result<Vec<_>, _>>()
            .expect("valid input");

        assert_eq!(
            events,
            vec![
                Event::Enter {
                    rule: "packet",
                    location: 0,
                },
                Event::Enter {
                    rule: "tag",
                    location: 3,
                },
                Event::Token {
                    span: Span::new(3, 4),
                },
                Event::Token {
                    span: Span::new(4, 5),
                },
                Event::Token {
                    span: Span::new(5, 6),
                },
                Event::Exit {
                    rule: "tag",
                    span: Span::new(3, 6),
                },
                Event::Exit {
                    rule: "packet",
                    span: Span::new(0, 6),
                },
            ]
        );
    }

    #[test]
    fn interpreter_rejects_missing_entry_and_reports_parse_failure() {
        let mut no_entry: ParserSet<&str> = ParserSet::new();
        no_entry.add_rule("a", Node::unicode(UnicodePattern::Char('a')));
        assert_eq!(
            no_entry.compile_with(&InterpreterCompiler).unwrap_err(),
            CompileError::NoEntry
        );

        let mut set = ParserSet::with_entry("word");
        set.add_rule(
            "word",
            Node::sequence(vec![
                Node::unicode(UnicodePattern::Str("hi".into())),
                Node::eof(),
            ]),
        );

        let interp = set
            .compile_with(&InterpreterCompiler)
            .expect("valid grammar");
        let err = interp
            .run(b"hi!")
            .collect::<Result<Vec<_>, _>>()
            .unwrap_err();
        assert_eq!(
            err,
            ParseError {
                location: 2,
                expected: Vec::new(),
            }
        );
    }
}
