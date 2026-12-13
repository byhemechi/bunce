use std::collections::{HashMap, VecDeque};
use std::fmt::{self, Display};
use std::hash::Hash;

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
                write!(
                    f,
                    "parser set validation failed with {} error(s)",
                    errors.len()
                )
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
    entry_id: usize,
    rule_names: Vec<N>,
    compiled_rules: Vec<Node<usize>>,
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

/// Compiler that validates a [`ParserSet`] and constructs an [`Interpreter`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct InterpreterCompiler;

impl InterpreterCompiler {
    /// Creates a new [`InterpreterCompiler`].
    pub const fn new() -> Self {
        Self
    }
}

fn lower_node<N: Display + Hash + Eq>(
    node: &Node<N>,
    rule_ids: &HashMap<N, usize>,
) -> Node<usize> {
    let kind = match &node.kind {
        Combinator::Empty => Combinator::Empty,
        Combinator::Eof => Combinator::Eof,
        Combinator::Atom(atom) => Combinator::Atom(atom.clone()),
        Combinator::RuleRef(name) => Combinator::RuleRef(rule_ids[name]),
        Combinator::Sequence(children) => {
            Combinator::Sequence(children.iter().map(|c| lower_node(c, rule_ids)).collect())
        }
        Combinator::Choice(branches) => {
            Combinator::Choice(branches.iter().map(|b| lower_node(b, rule_ids)).collect())
        }
        Combinator::Optional(inner) => Combinator::Optional(Box::new(lower_node(inner, rule_ids))),
        Combinator::ZeroOrMore(inner) => {
            Combinator::ZeroOrMore(Box::new(lower_node(inner, rule_ids)))
        }
        Combinator::OneOrMore(inner) => {
            Combinator::OneOrMore(Box::new(lower_node(inner, rule_ids)))
        }
        Combinator::Repeat { node, min, max } => Combinator::Repeat {
            node: Box::new(lower_node(node, rule_ids)),
            min: *min,
            max: *max,
        },
        Combinator::And(inner) => Combinator::And(Box::new(lower_node(inner, rule_ids))),
        Combinator::Not(inner) => Combinator::Not(Box::new(lower_node(inner, rule_ids))),
        Combinator::Eventually(target) => {
            Combinator::Eventually(Box::new(lower_node(target, rule_ids)))
        }
        Combinator::RepeatUntil { node, until } => Combinator::RepeatUntil {
            node: Box::new(lower_node(node, rule_ids)),
            until: Box::new(lower_node(until, rule_ids)),
        },
        Combinator::Recognize(inner) => {
            Combinator::Recognize(Box::new(lower_node(inner, rule_ids)))
        }
        Combinator::Label { node, label } => Combinator::Label {
            node: Box::new(lower_node(node, rule_ids)),
            label: label.clone(),
        },
    };
    Node {
        kind,
        exported: node.exported,
    }
}

impl<N: Display + Hash + Eq + Clone> Compiler<N> for InterpreterCompiler {
    type Program = Interpreter<N>;
    type Error = CompileError<N>;

    fn compile(&self, parser: ParserSet<N>) -> Result<Self::Program, Self::Error> {
        parser.validate().map_err(CompileError::Validation)?;
        let entry = parser.entry().cloned().ok_or(CompileError::NoEntry)?;

        let mut rule_names = Vec::with_capacity(parser.len());
        let mut rule_ids = HashMap::with_capacity(parser.len());
        for (idx, (name, _)) in parser.rules().enumerate() {
            rule_names.push(name.clone());
            rule_ids.insert(name.clone(), idx);
        }

        let mut compiled_rules = Vec::with_capacity(rule_names.len());
        for name in &rule_names {
            let node = parser.get_rule(name).expect("validated rule exists");
            compiled_rules.push(lower_node(node, &rule_ids));
        }

        let entry_id = rule_ids[&entry];
        Ok(Interpreter {
            parser,
            entry,
            entry_id,
            rule_names,
            compiled_rules,
        })
    }
}

impl<N: Display + Hash + Eq + Clone> Program<N> for Interpreter<N> {
    type Output<'a>
        = InterpreterOutput<'a, N>
    where
        Self: 'a;

    fn run<'a>(&'a self, input: &'a [u8]) -> Self::Output<'a> {
        let mut output = InterpreterOutput {
            rule_names: &self.rule_names,
            rules: &self.compiled_rules,
            input,
            stack: Vec::new(),
            ready: VecDeque::new(),
            speculative: Vec::new(),
            furthest_error: 0,
            expected: Vec::new(),
            in_negative_lookahead: 0,
            pending_result: None,
            finished: false,
        };
        output.enter_rule(self.entry_id, 0, true);
        output
    }
}

/// Pull-based streaming iterator of span and enter/exit [`Event`]s produced by [`Interpreter::run`].
///
/// Committed events are yielded incrementally as soon as no active backtracking frame can roll
/// them back, while speculative subtrees run recursively for low overhead.
pub struct InterpreterOutput<'a, N: Display + Hash> {
    rule_names: &'a [N],
    rules: &'a [Node<usize>],
    input: &'a [u8],
    stack: Vec<Frame<'a>>,
    ready: VecDeque<Result<Event<N>, ParseError>>,
    speculative: Vec<Event<N>>,
    furthest_error: Location,
    expected: Vec<String>,
    in_negative_lookahead: usize,
    pending_result: Option<Option<Location>>,
    finished: bool,
}

impl<N: Display + Hash + fmt::Debug> fmt::Debug for InterpreterOutput<'_, N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InterpreterOutput")
            .field("ready_len", &self.ready.len())
            .field("speculative_len", &self.speculative.len())
            .field("finished", &self.finished)
            .finish()
    }
}

enum Frame<'a> {
    Rule {
        rule_id: usize,
        start: Location,
        emit_rule: bool,
    },
    Sequence {
        children: &'a [Node<usize>],
        next_idx: usize,
        emit: bool,
    },
    ZeroOrMore {
        inner: &'a Node<usize>,
        cursor: Location,
        emit: bool,
    },
    OneOrMoreFirst {
        inner: &'a Node<usize>,
        start: Location,
        emit: bool,
    },
    RepeatMin {
        node: &'a Node<usize>,
        min: usize,
        max: Option<usize>,
        count: usize,
        emit: bool,
    },
    RepeatOpt {
        node: &'a Node<usize>,
        remaining: Option<usize>,
        cursor: Location,
        emit: bool,
    },
    RepeatUntil {
        node: &'a Node<usize>,
        until: &'a Node<usize>,
        cursor: Location,
        emit: bool,
    },
    Label {
        pos: Location,
        label: &'a str,
    },
}

impl<'a, N: Display + Hash + Eq + Clone> InterpreterOutput<'a, N> {
    #[inline]
    fn flush_speculative(&mut self) {
        for ev in self.speculative.drain(..) {
            self.ready.push_back(Ok(ev));
        }
    }

    #[inline]
    fn record_failure(&mut self, pos: Location) {
        if self.in_negative_lookahead == 0 && pos > self.furthest_error {
            self.furthest_error = pos;
            self.expected.clear();
        }
    }

    fn record_labeled_failure(&mut self, pos: Location, label: &str) {
        if self.in_negative_lookahead != 0 {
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

    // -----------------------------------------------------------------------
    // Committed streaming spine (backtrack_depth == 0)
    // -----------------------------------------------------------------------

    fn enter_rule(&mut self, rule_id: usize, pos: Location, emit: bool) {
        let node = &self.rules[rule_id];
        let emit_rule = emit && node.exported;
        if emit_rule {
            self.ready.push_back(Ok(Event::Enter {
                rule: self.rule_names[rule_id].clone(),
                location: pos,
            }));
        }
        self.stack.push(Frame::Rule {
            rule_id,
            start: pos,
            emit_rule,
        });
        self.enter_combinator(&node.kind, pos, emit_rule);
    }

    fn enter_node(&mut self, node: &'a Node<usize>, pos: Location, emit: bool) {
        let child_emit = emit && node.exported;
        if !child_emit {
            let res = self.eval_combinator_sync(&node.kind, pos, false);
            self.pending_result = Some(res);
            return;
        }
        self.enter_combinator(&node.kind, pos, true);
    }

    fn enter_combinator(&mut self, combinator: &'a Combinator<usize>, pos: Location, emit: bool) {
        match combinator {
            Combinator::Empty => {
                self.pending_result = Some(Some(pos));
            }
            Combinator::Eof => {
                if pos == self.input.len() {
                    self.pending_result = Some(Some(pos));
                } else {
                    self.record_failure(pos);
                    self.pending_result = Some(None);
                }
            }
            Combinator::Atom(atom) => match self.match_atom(atom, pos) {
                Some(end) => {
                    if emit {
                        self.ready.push_back(Ok(Event::Token {
                            span: Span::new(pos, end),
                        }));
                    }
                    self.pending_result = Some(Some(end));
                }
                None => {
                    self.record_failure(pos);
                    self.pending_result = Some(None);
                }
            },
            Combinator::RuleRef(target_id) => {
                self.enter_rule(*target_id, pos, emit);
            }
            Combinator::Sequence(children) => {
                if children.is_empty() {
                    self.pending_result = Some(Some(pos));
                    return;
                }
                self.stack.push(Frame::Sequence {
                    children,
                    next_idx: 1,
                    emit,
                });
                self.enter_node(&children[0], pos, emit);
            }
            Combinator::Choice(branches) => {
                if branches.is_empty() {
                    self.pending_result = Some(None);
                    return;
                }
                // Speculative prefix branches run recursively; only the last branch streams directly.
                for branch in &branches[..branches.len() - 1] {
                    self.speculative.clear();
                    if let Some(end) = self.eval_node_sync(branch, pos, emit) {
                        self.flush_speculative();
                        self.pending_result = Some(Some(end));
                        return;
                    }
                    self.speculative.clear();
                }
                self.enter_node(&branches[branches.len() - 1], pos, emit);
            }
            Combinator::Optional(inner) => {
                self.speculative.clear();
                match self.eval_node_sync(inner, pos, emit) {
                    Some(end) => {
                        self.flush_speculative();
                        self.pending_result = Some(Some(end));
                    }
                    None => {
                        self.speculative.clear();
                        self.pending_result = Some(Some(pos));
                    }
                }
            }
            Combinator::ZeroOrMore(inner) => {
                self.speculative.clear();
                match self.eval_node_sync(inner, pos, emit) {
                    Some(next) if next > pos => {
                        self.flush_speculative();
                        self.stack.push(Frame::ZeroOrMore {
                            inner,
                            cursor: next,
                            emit,
                        });
                    }
                    _ => {
                        self.speculative.clear();
                        self.pending_result = Some(Some(pos));
                    }
                }
            }
            Combinator::OneOrMore(inner) => {
                self.stack.push(Frame::OneOrMoreFirst {
                    inner,
                    start: pos,
                    emit,
                });
                self.enter_node(inner, pos, emit);
            }
            Combinator::Repeat { node, min, max } => {
                if *min == 0 {
                    match *max {
                        Some(0) => {
                            self.pending_result = Some(Some(pos));
                        }
                        remaining => {
                            self.speculative.clear();
                            match self.eval_node_sync(node, pos, emit) {
                                Some(next) if next > pos => {
                                    self.flush_speculative();
                                    let next_rem = remaining.map(|r| r - 1);
                                    if next_rem == Some(0) {
                                        self.pending_result = Some(Some(next));
                                    } else {
                                        self.stack.push(Frame::RepeatOpt {
                                            node,
                                            remaining: next_rem,
                                            cursor: next,
                                            emit,
                                        });
                                    }
                                }
                                _ => {
                                    self.speculative.clear();
                                    self.pending_result = Some(Some(pos));
                                }
                            }
                        }
                    }
                } else {
                    self.stack.push(Frame::RepeatMin {
                        node,
                        min: *min,
                        max: *max,
                        count: 0,
                        emit,
                    });
                    self.enter_node(node, pos, emit);
                }
            }
            Combinator::And(inner) => {
                let matched = self.eval_node_sync(inner, pos, false).is_some();
                self.pending_result = Some(if matched { Some(pos) } else { None });
            }
            Combinator::Not(inner) => {
                self.in_negative_lookahead += 1;
                let matched = self.eval_node_sync(inner, pos, false).is_some();
                self.in_negative_lookahead -= 1;
                if matched {
                    self.record_failure(pos);
                    self.pending_result = Some(None);
                } else {
                    self.pending_result = Some(Some(pos));
                }
            }
            Combinator::Eventually(target) => {
                self.in_negative_lookahead += 1;
                let mut cursor = pos;
                loop {
                    self.speculative.clear();
                    if let Some(end) = self.eval_node_sync(target, cursor, emit) {
                        self.in_negative_lookahead -= 1;
                        self.flush_speculative();
                        self.pending_result = Some(Some(end));
                        return;
                    }
                    self.speculative.clear();
                    if cursor >= self.input.len() {
                        self.in_negative_lookahead -= 1;
                        self.record_failure(pos);
                        self.pending_result = Some(None);
                        return;
                    }
                    cursor += 1;
                }
            }
            Combinator::RepeatUntil { node, until } => {
                self.stack.push(Frame::RepeatUntil {
                    node,
                    until,
                    cursor: pos,
                    emit,
                });
            }
            Combinator::Recognize(inner) => match self.eval_node_sync(inner, pos, false) {
                Some(end) => {
                    if emit {
                        self.ready.push_back(Ok(Event::Token {
                            span: Span::new(pos, end),
                        }));
                    }
                    self.pending_result = Some(Some(end));
                }
                None => {
                    self.pending_result = Some(None);
                }
            },
            Combinator::Label { node, label } => {
                self.stack.push(Frame::Label { pos, label });
                self.enter_node(node, pos, emit);
            }
        }
    }

    fn step_machine(&mut self) {
        if let Some(result) = self.pending_result.take() {
            let Some(frame) = self.stack.pop() else {
                self.finished = true;
                if result.is_none() {
                    let err = ParseError {
                        location: self.furthest_error,
                        expected: std::mem::take(&mut self.expected),
                    };
                    self.ready.push_back(Err(err));
                }
                return;
            };

            match frame {
                Frame::Rule {
                    rule_id,
                    start,
                    emit_rule,
                } => match result {
                    Some(end) => {
                        if emit_rule {
                            self.ready.push_back(Ok(Event::Exit {
                                rule: self.rule_names[rule_id].clone(),
                                span: Span::new(start, end),
                            }));
                        }
                        self.pending_result = Some(Some(end));
                    }
                    None => {
                        self.pending_result = Some(None);
                    }
                },
                Frame::Sequence {
                    children,
                    next_idx,
                    emit,
                } => match result {
                    Some(cursor) => {
                        if next_idx < children.len() {
                            let next_child = &children[next_idx];
                            self.stack.push(Frame::Sequence {
                                children,
                                next_idx: next_idx + 1,
                                emit,
                            });
                            self.enter_node(next_child, cursor, emit);
                        } else {
                            self.pending_result = Some(Some(cursor));
                        }
                    }
                    None => {
                        self.pending_result = Some(None);
                    }
                },
                Frame::OneOrMoreFirst { inner, start, emit } => match result {
                    Some(first) => {
                        if first > start {
                            self.stack.push(Frame::ZeroOrMore {
                                inner,
                                cursor: first,
                                emit,
                            });
                        } else {
                            self.pending_result = Some(Some(first));
                        }
                    }
                    None => {
                        self.pending_result = Some(None);
                    }
                },
                Frame::RepeatMin {
                    node,
                    min,
                    max,
                    count,
                    emit,
                } => match result {
                    Some(next) => {
                        let next_count = count + 1;
                        if next_count < min {
                            self.stack.push(Frame::RepeatMin {
                                node,
                                min,
                                max,
                                count: next_count,
                                emit,
                            });
                            self.enter_node(node, next, emit);
                        } else {
                            let remaining = max.map(|m| m.saturating_sub(min));
                            if remaining == Some(0) {
                                self.pending_result = Some(Some(next));
                            } else {
                                self.stack.push(Frame::RepeatOpt {
                                    node,
                                    remaining,
                                    cursor: next,
                                    emit,
                                });
                            }
                        }
                    }
                    None => {
                        self.pending_result = Some(None);
                    }
                },
                Frame::Label { pos, label } => match result {
                    Some(end) => {
                        self.pending_result = Some(Some(end));
                    }
                    None => {
                        self.record_labeled_failure(pos, label);
                        self.pending_result = Some(None);
                    }
                },
                Frame::ZeroOrMore { .. }
                | Frame::RepeatOpt { .. }
                | Frame::RepeatUntil { .. } => {
                    unreachable!("loop frames are driven directly when pending_result is None")
                }
            }
            return;
        }

        // Drive an active streaming loop frame for one committed iteration.
        let Some(frame) = self.stack.pop() else {
            self.finished = true;
            return;
        };

        match frame {
            Frame::ZeroOrMore {
                inner,
                cursor,
                emit,
            } => {
                self.speculative.clear();
                match self.eval_node_sync(inner, cursor, emit) {
                    Some(next) if next > cursor => {
                        self.flush_speculative();
                        self.stack.push(Frame::ZeroOrMore {
                            inner,
                            cursor: next,
                            emit,
                        });
                    }
                    _ => {
                        self.speculative.clear();
                        self.pending_result = Some(Some(cursor));
                    }
                }
            }
            Frame::RepeatOpt {
                node,
                remaining,
                cursor,
                emit,
            } => {
                self.speculative.clear();
                match self.eval_node_sync(node, cursor, emit) {
                    Some(next) if next > cursor => {
                        self.flush_speculative();
                        let next_rem = remaining.map(|r| r - 1);
                        if next_rem == Some(0) {
                            self.pending_result = Some(Some(next));
                        } else {
                            self.stack.push(Frame::RepeatOpt {
                                node,
                                remaining: next_rem,
                                cursor: next,
                                emit,
                            });
                        }
                    }
                    _ => {
                        self.speculative.clear();
                        self.pending_result = Some(Some(cursor));
                    }
                }
            }
            Frame::RepeatUntil {
                node,
                until,
                cursor,
                emit,
            } => {
                self.in_negative_lookahead += 1;
                let stop = self.eval_node_sync(until, cursor, false).is_some();
                self.in_negative_lookahead -= 1;
                if stop {
                    self.pending_result = Some(Some(cursor));
                } else {
                    self.speculative.clear();
                    match self.eval_node_sync(node, cursor, emit) {
                        Some(next) if next > cursor => {
                            self.flush_speculative();
                            self.stack.push(Frame::RepeatUntil {
                                node,
                                until,
                                cursor: next,
                                emit,
                            });
                        }
                        _ => {
                            self.speculative.clear();
                            self.pending_result = Some(Some(cursor));
                        }
                    }
                }
            }
            other => {
                self.stack.push(other);
                self.finished = true;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Fast recursive evaluation for speculative subtrees
    // -----------------------------------------------------------------------

    fn eval_rule_sync(&mut self, rule_id: usize, pos: Location, emit: bool) -> Option<Location> {
        let node = &self.rules[rule_id];
        let emit_rule = emit && node.exported;
        let saved_events = self.speculative.len();

        if emit_rule {
            self.speculative.push(Event::Enter {
                rule: self.rule_names[rule_id].clone(),
                location: pos,
            });
        }

        match self.eval_combinator_sync(&node.kind, pos, emit_rule) {
            Some(end) => {
                if emit_rule {
                    self.speculative.push(Event::Exit {
                        rule: self.rule_names[rule_id].clone(),
                        span: Span::new(pos, end),
                    });
                }
                Some(end)
            }
            None => {
                self.speculative.truncate(saved_events);
                None
            }
        }
    }

    #[inline]
    fn eval_node_sync(
        &mut self,
        node: &'a Node<usize>,
        pos: Location,
        emit: bool,
    ) -> Option<Location> {
        self.eval_combinator_sync(&node.kind, pos, emit && node.exported)
    }

    fn eval_combinator_sync(
        &mut self,
        combinator: &'a Combinator<usize>,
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
                        self.speculative.push(Event::Token {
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
            Combinator::RuleRef(target_id) => self.eval_rule_sync(*target_id, pos, emit),
            Combinator::Sequence(children) => {
                let saved_events = self.speculative.len();
                let mut cursor = pos;
                for child in children {
                    match self.eval_node_sync(child, cursor, emit) {
                        Some(next) => cursor = next,
                        None => {
                            self.speculative.truncate(saved_events);
                            return None;
                        }
                    }
                }
                Some(cursor)
            }
            Combinator::Choice(branches) => {
                for branch in branches {
                    let saved_events = self.speculative.len();
                    if let Some(next) = self.eval_node_sync(branch, pos, emit) {
                        return Some(next);
                    }
                    self.speculative.truncate(saved_events);
                }
                None
            }
            Combinator::Optional(inner) => {
                let saved_events = self.speculative.len();
                match self.eval_node_sync(inner, pos, emit) {
                    Some(next) => Some(next),
                    None => {
                        self.speculative.truncate(saved_events);
                        Some(pos)
                    }
                }
            }
            Combinator::ZeroOrMore(inner) => {
                let mut cursor = pos;
                loop {
                    let saved_events = self.speculative.len();
                    match self.eval_node_sync(inner, cursor, emit) {
                        Some(next) if next > cursor => cursor = next,
                        _ => {
                            self.speculative.truncate(saved_events);
                            break;
                        }
                    }
                }
                Some(cursor)
            }
            Combinator::OneOrMore(inner) => {
                let saved_first = self.speculative.len();
                let mut cursor = match self.eval_node_sync(inner, pos, emit) {
                    Some(next) => next,
                    None => {
                        self.speculative.truncate(saved_first);
                        return None;
                    }
                };
                if cursor > pos {
                    loop {
                        let saved_events = self.speculative.len();
                        match self.eval_node_sync(inner, cursor, emit) {
                            Some(next) if next > cursor => cursor = next,
                            _ => {
                                self.speculative.truncate(saved_events);
                                break;
                            }
                        }
                    }
                }
                Some(cursor)
            }
            Combinator::Repeat { node, min, max } => {
                let saved_outer = self.speculative.len();
                let mut cursor = pos;
                let mut count = 0;

                while count < *min {
                    match self.eval_node_sync(node, cursor, emit) {
                        Some(next) => {
                            cursor = next;
                            count += 1;
                        }
                        None => {
                            self.speculative.truncate(saved_outer);
                            return None;
                        }
                    }
                }

                while max.is_none_or(|m| count < m) {
                    let saved_iter = self.speculative.len();
                    match self.eval_node_sync(node, cursor, emit) {
                        Some(next) if next > cursor => {
                            cursor = next;
                            count += 1;
                        }
                        _ => {
                            self.speculative.truncate(saved_iter);
                            break;
                        }
                    }
                }

                Some(cursor)
            }
            Combinator::And(inner) => {
                let matched = self.eval_node_sync(inner, pos, false).is_some();
                if matched { Some(pos) } else { None }
            }
            Combinator::Not(inner) => {
                self.in_negative_lookahead += 1;
                let matched = self.eval_node_sync(inner, pos, false).is_some();
                self.in_negative_lookahead -= 1;
                if matched {
                    self.record_failure(pos);
                    None
                } else {
                    Some(pos)
                }
            }
            Combinator::Eventually(target) => {
                let saved_events = self.speculative.len();
                self.in_negative_lookahead += 1;
                let mut cursor = pos;
                loop {
                    if let Some(end) = self.eval_node_sync(target, cursor, emit) {
                        self.in_negative_lookahead -= 1;
                        return Some(end);
                    }
                    self.speculative.truncate(saved_events);
                    if cursor >= self.input.len() {
                        self.in_negative_lookahead -= 1;
                        self.record_failure(pos);
                        return None;
                    }
                    cursor += 1;
                }
            }
            Combinator::RepeatUntil { node, until } => {
                let mut cursor = pos;
                loop {
                    self.in_negative_lookahead += 1;
                    let stop = self.eval_node_sync(until, cursor, false).is_some();
                    self.in_negative_lookahead -= 1;
                    if stop {
                        break;
                    }
                    let saved_iter = self.speculative.len();
                    match self.eval_node_sync(node, cursor, emit) {
                        Some(next) if next > cursor => cursor = next,
                        _ => {
                            self.speculative.truncate(saved_iter);
                            break;
                        }
                    }
                }
                Some(cursor)
            }
            Combinator::Recognize(inner) => {
                let end = self.eval_node_sync(inner, pos, false)?;
                if emit {
                    self.speculative.push(Event::Token {
                        span: Span::new(pos, end),
                    });
                }
                Some(end)
            }
            Combinator::Label { node, label } => match self.eval_node_sync(node, pos, emit) {
                Some(end) => Some(end),
                None => {
                    self.record_labeled_failure(pos, label);
                    None
                }
            },
        }
    }

    #[inline]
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

impl<N: Display + Hash + Eq + Clone> Iterator for InterpreterOutput<'_, N> {
    type Item = Result<Event<N>, ParseError>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(item) = self.ready.pop_front() {
                return Some(item);
            }
            if self.finished {
                return None;
            }
            self.step_machine();
        }
    }

    fn fold<B, F>(mut self, mut init: B, mut f: F) -> B
    where
        Self: Sized,
        F: FnMut(B, Self::Item) -> B,
    {
        loop {
            while let Some(item) = self.ready.pop_front() {
                init = f(init, item);
            }
            if self.finished {
                return init;
            }
            self.step_machine();
        }
    }
}

impl<N: Display + Hash + Eq + Clone> ProgramOutput<N> for InterpreterOutput<'_, N> {
    type Error = ParseError;
}

#[inline]
fn decode_utf8_char(bytes: &[u8]) -> Option<(char, usize)> {
    let first = *bytes.first()?;
    if first < 0x80 {
        return Some((first as char, 1));
    }
    let width = match first {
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
