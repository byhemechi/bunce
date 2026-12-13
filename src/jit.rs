use std::collections::{HashMap, HashSet};
use std::fmt::{self, Display};
use std::hash::Hash;
use std::mem::offset_of;

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    AbiParam, Function, InstBuilder, MachMemFlags, StackSlotData, StackSlotKind, Value, types,
};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{FuncId, Linkage, Module};

use crate::atom::{Atom, ByteClass, BytePattern, UnicodeClass, UnicodePattern, UnicodeRange};
use crate::combinator::{Combinator, Node};
use crate::compiler::Compiler;
use crate::interpreter::ParseError;
use crate::output::{Event, Location, ProgramOutput, Span};
use crate::parser_set::{ParserSet, ValidationError};
use crate::program::Program;

/// Errors returned when JIT-compiling a [`ParserSet`] with Cranelift.
#[derive(Debug)]
pub enum JitError<N: Display + Hash> {
    /// The [`ParserSet`] does not have an entry rule configured.
    NoEntry,
    /// The [`ParserSet`] failed grammar validation.
    Validation(Vec<ValidationError<N>>),
    /// Cranelift failed to initialize or compile the grammar.
    Cranelift(String),
}

impl<N: Display + Hash> Display for JitError<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            JitError::NoEntry => write!(f, "parser set has no entry rule configured"),
            JitError::Validation(errors) => {
                write!(f, "parser set validation failed with {} error(s)", errors.len())
            }
            JitError::Cranelift(msg) => write!(f, "cranelift JIT error: {msg}"),
        }
    }
}

impl<N: Display + Hash + fmt::Debug> std::error::Error for JitError<N> {}

/// Pull-based streaming iterator of span and enter/exit [`Event`]s produced by [`JitProgram::run`].
///
/// Committed top-level steps execute natively in Cranelift-compiled code and yield their
/// events incrementally before subsequent steps are parsed.
pub struct JitOutput<'a, N: Display + Hash> {
    program: &'a JitProgram<N>,
    input: &'a [u8],
    stack: Vec<JitFrame<'a>>,
    raw_events: Vec<RawEvent>,
    raw_idx: usize,
    furthest_error: usize,
    expected_ids: Vec<usize>,
    pending_result: Option<isize>,
    pending_error: Option<ParseError>,
    finished: bool,
}

impl<N: Display + Hash + fmt::Debug> fmt::Debug for JitOutput<'_, N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("JitOutput")
            .field("buffered_events", &(self.raw_events.len() - self.raw_idx))
            .field("finished", &self.finished)
            .finish()
    }
}

enum JitFrame<'a> {
    Rule {
        rule_id: usize,
        start: usize,
        emit: bool,
    },
    Sequence {
        steps: &'a [StreamStep],
        next_idx: usize,
    },
    ZeroOrMore {
        body_fn: usize,
        cursor: usize,
        emit: bool,
    },
    OneOrMoreFirst {
        body_fn: usize,
        start: usize,
        emit: bool,
    },
    RepeatMin {
        body_fn: usize,
        min: usize,
        max: Option<usize>,
        count: usize,
        cursor: usize,
        emit: bool,
    },
    RepeatOpt {
        body_fn: usize,
        remaining: Option<usize>,
        cursor: usize,
        emit: bool,
    },
    RepeatUntil {
        body_fn: usize,
        until_fn: usize,
        cursor: usize,
        emit: bool,
    },
    Label {
        pos: usize,
        label_id: usize,
    },
}

enum StreamStep {
    Call {
        fn_idx: usize,
        emit: bool,
    },
    Rule {
        rule_id: usize,
        emit: bool,
        inner: Box<StreamStep>,
    },
    Sequence(Vec<StreamStep>),
    Choice {
        prefix_calls: Vec<(usize, bool)>,
        last: Box<StreamStep>,
    },
    ZeroOrMore {
        body_fn: usize,
        emit: bool,
    },
    OneOrMore {
        first: Box<StreamStep>,
        body_fn: usize,
        emit: bool,
    },
    Repeat {
        body_fn: usize,
        min: usize,
        max: Option<usize>,
        emit: bool,
    },
    RepeatUntil {
        body_fn: usize,
        until_fn: usize,
        emit: bool,
    },
    Label {
        inner: Box<StreamStep>,
        label_id: usize,
    },
}

impl<'a, N: Display + Hash + Clone> JitOutput<'a, N> {
    #[inline]
    fn call_jit(&mut self, fn_idx: usize, pos: usize, emit: bool, neg_depth: usize) -> isize {
        let mut ctx = JitContext {
            input_ptr: self.input.as_ptr(),
            input_len: self.input.len(),
            events_data: self.raw_events.as_mut_ptr(),
            events_len: self.raw_events.len(),
            events_cap: self.raw_events.capacity(),
            events_vec: &mut self.raw_events,
            furthest_error: self.furthest_error,
            expected_ptr: &mut self.expected_ids,
            in_negative_lookahead: neg_depth,
        };
        // SAFETY: `self.program.fns[fn_idx]` was finalized by `self.program._module`
        // and stays valid for `'a`. `ctx` points to valid stack/slice data for the call,
        // and every slot `0..ctx.events_len` is initialized by JIT code or prior pushes.
        let res = unsafe { (self.program.fns[fn_idx])(&mut ctx, pos, u8::from(emit)) };
        unsafe {
            self.raw_events.set_len(ctx.events_len);
        }
        self.furthest_error = ctx.furthest_error;
        res
    }

    fn record_label(&mut self, pos: usize, label_id: usize) {
        if pos > self.furthest_error {
            self.furthest_error = pos;
            self.expected_ids.clear();
            self.expected_ids.push(label_id);
        } else if pos == self.furthest_error && !self.expected_ids.contains(&label_id) {
            self.expected_ids.push(label_id);
        }
    }

    fn enter_step(&mut self, step: &'a StreamStep, pos: usize) {
        match step {
            StreamStep::Call { fn_idx, emit } => {
                let res = self.call_jit(*fn_idx, pos, *emit, 0);
                self.pending_result = Some(res);
            }
            StreamStep::Rule {
                rule_id,
                emit,
                inner,
            } => {
                if *emit {
                    self.raw_events.push(RawEvent::enter(*rule_id, pos));
                }
                self.stack.push(JitFrame::Rule {
                    rule_id: *rule_id,
                    start: pos,
                    emit: *emit,
                });
                self.enter_step(inner, pos);
            }
            StreamStep::Sequence(steps) => {
                if steps.is_empty() {
                    self.pending_result = Some(pos as isize);
                    return;
                }
                self.stack.push(JitFrame::Sequence { steps, next_idx: 1 });
                self.enter_step(&steps[0], pos);
            }
            StreamStep::Choice { prefix_calls, last } => {
                for &(fn_idx, emit) in prefix_calls {
                    let saved = self.raw_events.len();
                    let res = self.call_jit(fn_idx, pos, emit, 0);
                    if res >= 0 {
                        self.pending_result = Some(res);
                        return;
                    }
                    self.raw_events.truncate(saved);
                }
                self.enter_step(last, pos);
            }
            StreamStep::ZeroOrMore { body_fn, emit } => {
                let saved = self.raw_events.len();
                let res = self.call_jit(*body_fn, pos, *emit, 0);
                if res > pos as isize {
                    self.stack.push(JitFrame::ZeroOrMore {
                        body_fn: *body_fn,
                        cursor: res as usize,
                        emit: *emit,
                    });
                } else {
                    self.raw_events.truncate(saved);
                    self.pending_result = Some(pos as isize);
                }
            }
            StreamStep::OneOrMore {
                first,
                body_fn,
                emit,
            } => {
                self.stack.push(JitFrame::OneOrMoreFirst {
                    body_fn: *body_fn,
                    start: pos,
                    emit: *emit,
                });
                self.enter_step(first, pos);
            }
            StreamStep::Repeat {
                body_fn,
                min,
                max,
                emit,
            } => {
                if *min == 0 {
                    match *max {
                        Some(0) => {
                            self.pending_result = Some(pos as isize);
                        }
                        remaining => {
                            let saved = self.raw_events.len();
                            let res = self.call_jit(*body_fn, pos, *emit, 0);
                            if res > pos as isize {
                                let next_rem = remaining.map(|r| r - 1);
                                if next_rem == Some(0) {
                                    self.pending_result = Some(res);
                                } else {
                                    self.stack.push(JitFrame::RepeatOpt {
                                        body_fn: *body_fn,
                                        remaining: next_rem,
                                        cursor: res as usize,
                                        emit: *emit,
                                    });
                                }
                            } else {
                                self.raw_events.truncate(saved);
                                self.pending_result = Some(pos as isize);
                            }
                        }
                    }
                } else {
                    self.stack.push(JitFrame::RepeatMin {
                        body_fn: *body_fn,
                        min: *min,
                        max: *max,
                        count: 0,
                        cursor: pos,
                        emit: *emit,
                    });
                }
            }
            StreamStep::RepeatUntil {
                body_fn,
                until_fn,
                emit,
            } => {
                self.stack.push(JitFrame::RepeatUntil {
                    body_fn: *body_fn,
                    until_fn: *until_fn,
                    cursor: pos,
                    emit: *emit,
                });
            }
            StreamStep::Label { inner, label_id } => {
                self.stack.push(JitFrame::Label {
                    pos,
                    label_id: *label_id,
                });
                self.enter_step(inner, pos);
            }
        }
    }

    fn step_machine(&mut self) {
        if let Some(res) = self.pending_result.take() {
            let Some(frame) = self.stack.pop() else {
                self.finished = true;
                if res < 0 {
                    let expected = self
                        .expected_ids
                        .iter()
                        .map(|&id| self.program.labels[id].clone())
                        .collect();
                    self.pending_error = Some(ParseError {
                        location: self.furthest_error,
                        expected,
                    });
                }
                return;
            };

            match frame {
                JitFrame::Rule {
                    rule_id,
                    start,
                    emit,
                } => {
                    if res >= 0 {
                        if emit {
                            self.raw_events
                                .push(RawEvent::exit(rule_id, start, res as usize));
                        }
                        self.pending_result = Some(res);
                    } else {
                        self.pending_result = Some(-1);
                    }
                }
                JitFrame::Sequence { steps, next_idx } => {
                    if res >= 0 {
                        if next_idx < steps.len() {
                            self.stack.push(JitFrame::Sequence {
                                steps,
                                next_idx: next_idx + 1,
                            });
                            self.enter_step(&steps[next_idx], res as usize);
                        } else {
                            self.pending_result = Some(res);
                        }
                    } else {
                        self.pending_result = Some(-1);
                    }
                }
                JitFrame::OneOrMoreFirst {
                    body_fn,
                    start,
                    emit,
                } => {
                    if res >= 0 {
                        let first_end = res as usize;
                        if first_end > start {
                            self.stack.push(JitFrame::ZeroOrMore {
                                body_fn,
                                cursor: first_end,
                                emit,
                            });
                        } else {
                            self.pending_result = Some(res);
                        }
                    } else {
                        self.pending_result = Some(-1);
                    }
                }
                JitFrame::Label { pos, label_id } => {
                    if res >= 0 {
                        self.pending_result = Some(res);
                    } else {
                        self.record_label(pos, label_id);
                        self.pending_result = Some(-1);
                    }
                }
                JitFrame::ZeroOrMore { .. }
                | JitFrame::RepeatMin { .. }
                | JitFrame::RepeatOpt { .. }
                | JitFrame::RepeatUntil { .. } => {
                    unreachable!("loop frames are driven directly when pending_result is None")
                }
            }
            return;
        }

        // Drive an active loop frame for one iteration.
        let Some(frame) = self.stack.pop() else {
            self.finished = true;
            return;
        };

        match frame {
            JitFrame::ZeroOrMore {
                body_fn,
                cursor,
                emit,
            } => {
                let saved = self.raw_events.len();
                let res = self.call_jit(body_fn, cursor, emit, 0);
                if res > cursor as isize {
                    self.stack.push(JitFrame::ZeroOrMore {
                        body_fn,
                        cursor: res as usize,
                        emit,
                    });
                } else {
                    self.raw_events.truncate(saved);
                    self.pending_result = Some(cursor as isize);
                }
            }
            JitFrame::RepeatMin {
                body_fn,
                min,
                max,
                count,
                cursor,
                emit,
            } => {
                let res = self.call_jit(body_fn, cursor, emit, 0);
                if res >= 0 {
                    let next_count = count + 1;
                    let next_cursor = res as usize;
                    if next_count < min {
                        self.stack.push(JitFrame::RepeatMin {
                            body_fn,
                            min,
                            max,
                            count: next_count,
                            cursor: next_cursor,
                            emit,
                        });
                    } else {
                        let remaining = max.map(|m| m.saturating_sub(min));
                        if remaining == Some(0) {
                            self.pending_result = Some(res);
                        } else {
                            self.stack.push(JitFrame::RepeatOpt {
                                body_fn,
                                remaining,
                                cursor: next_cursor,
                                emit,
                            });
                        }
                    }
                } else {
                    self.pending_result = Some(-1);
                }
            }
            JitFrame::RepeatOpt {
                body_fn,
                remaining,
                cursor,
                emit,
            } => {
                let saved = self.raw_events.len();
                let res = self.call_jit(body_fn, cursor, emit, 0);
                if res > cursor as isize {
                    let next_rem = remaining.map(|r| r - 1);
                    if next_rem == Some(0) {
                        self.pending_result = Some(res);
                    } else {
                        self.stack.push(JitFrame::RepeatOpt {
                            body_fn,
                            remaining: next_rem,
                            cursor: res as usize,
                            emit,
                        });
                    }
                } else {
                    self.raw_events.truncate(saved);
                    self.pending_result = Some(cursor as isize);
                }
            }
            JitFrame::RepeatUntil {
                body_fn,
                until_fn,
                cursor,
                emit,
            } => {
                let stop = self.call_jit(until_fn, cursor, false, 1);
                if stop >= 0 {
                    self.pending_result = Some(cursor as isize);
                } else {
                    let saved = self.raw_events.len();
                    let res = self.call_jit(body_fn, cursor, emit, 0);
                    if res > cursor as isize {
                        self.stack.push(JitFrame::RepeatUntil {
                            body_fn,
                            until_fn,
                            cursor: res as usize,
                            emit,
                        });
                    } else {
                        self.raw_events.truncate(saved);
                        self.pending_result = Some(cursor as isize);
                    }
                }
            }
            other => {
                self.stack.push(other);
                self.finished = true;
            }
        }
    }

    #[inline]
    fn materialize_raw(&self, raw: RawEvent) -> Event<N> {
        match raw.kind {
            RAW_EVENT_ENTER => Event::Enter {
                rule: self.program.rules[raw.rule_id].clone(),
                location: raw.start,
            },
            RAW_EVENT_EXIT => Event::Exit {
                rule: self.program.rules[raw.rule_id].clone(),
                span: Span::new(raw.start, raw.end),
            },
            _ => Event::Token {
                span: Span::new(raw.start, raw.end),
            },
        }
    }
}

impl<N: Display + Hash + Clone> Iterator for JitOutput<'_, N> {
    type Item = Result<Event<N>, ParseError>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if self.raw_idx < self.raw_events.len() {
                let raw = self.raw_events[self.raw_idx];
                self.raw_idx += 1;
                if self.raw_idx == self.raw_events.len() {
                    self.raw_events.clear();
                    self.raw_idx = 0;
                }
                return Some(Ok(self.materialize_raw(raw)));
            }
            if let Some(err) = self.pending_error.take() {
                return Some(Err(err));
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
            if self.raw_idx < self.raw_events.len() {
                for i in self.raw_idx..self.raw_events.len() {
                    let ev = self.materialize_raw(self.raw_events[i]);
                    init = f(init, Ok(ev));
                }
                self.raw_events.clear();
                self.raw_idx = 0;
            }
            if let Some(err) = self.pending_error.take() {
                init = f(init, Err(err));
            }
            if self.finished {
                return init;
            }
            self.step_machine();
        }
    }
}

impl<N: Display + Hash + Clone> ProgramOutput<N> for JitOutput<'_, N> {
    type Error = ParseError;
}

type EntryFn = unsafe extern "C" fn(*mut JitContext, usize, u8) -> isize;

/// A Cranelift JIT-compiled backend implementing [`Program`].
pub struct JitProgram<N: Display + Hash> {
    _module: JITModule,
    _literals: Vec<Box<[u8]>>,
    rules: Vec<N>,
    labels: Vec<String>,
    fns: Vec<EntryFn>,
    plan: StreamStep,
}

impl<N: Display + Hash + fmt::Debug> fmt::Debug for JitProgram<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("JitProgram")
            .field("rule_count", &self.rules.len())
            .finish()
    }
}

/// Optimization level passed to Cranelift by [`JitCompiler`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OptLevel {
    /// No optimizations (fastest compilation).
    None,
    /// Optimize for execution speed.
    #[default]
    Speed,
    /// Optimize for both execution speed and code size.
    SpeedAndSize,
}

impl OptLevel {
    fn as_cranelift_str(self) -> &'static str {
        match self {
            OptLevel::None => "none",
            OptLevel::Speed => "speed",
            OptLevel::SpeedAndSize => "speed_and_size",
        }
    }
}

/// Configurable Cranelift JIT [`Compiler`] producing [`JitProgram`] instances.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct JitCompiler {
    opt_level: OptLevel,
}

impl JitCompiler {
    /// Creates a new [`JitCompiler`] with the default optimization level ([`OptLevel::Speed`]).
    pub const fn new() -> Self {
        Self {
            opt_level: OptLevel::Speed,
        }
    }

    /// Sets the Cranelift optimization level.
    pub const fn with_opt_level(mut self, opt_level: OptLevel) -> Self {
        self.opt_level = opt_level;
        self
    }

    /// Returns the configured Cranelift optimization level.
    pub const fn opt_level(&self) -> OptLevel {
        self.opt_level
    }
}

impl<N: Display + Hash + Eq + Clone> Compiler<N> for JitCompiler {
    type Program = JitProgram<N>;
    type Error = JitError<N>;

    fn compile(&self, parser: ParserSet<N>) -> Result<Self::Program, Self::Error> {
        parser.validate().map_err(JitError::Validation)?;
        let entry = parser.entry().cloned().ok_or(JitError::NoEntry)?;
        compile_parser(&parser, &entry, self.opt_level)
    }
}

impl<N: Display + Hash + Eq + Clone> Program<N> for JitProgram<N> {
    type Output<'a>
        = JitOutput<'a, N>
    where
        Self: 'a;

    fn run<'a>(&'a self, input: &'a [u8]) -> Self::Output<'a> {
        let mut output = JitOutput {
            program: self,
            input,
            stack: Vec::new(),
            raw_events: Vec::new(),
            raw_idx: 0,
            furthest_error: 0,
            expected_ids: Vec::new(),
            pending_result: None,
            pending_error: None,
            finished: false,
        };
        output.enter_step(&self.plan, 0);
        output
    }
}

// ---------------------------------------------------------------------------
// Runtime ABI shared between Rust and JIT-compiled code
// ---------------------------------------------------------------------------

const RAW_EVENT_ENTER: usize = 0;
const RAW_EVENT_EXIT: usize = 1;
const RAW_EVENT_TOKEN: usize = 2;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct RawEvent {
    kind: usize,
    rule_id: usize,
    start: Location,
    end: Location,
}

impl RawEvent {
    #[inline]
    const fn enter(rule_id: usize, location: Location) -> Self {
        Self {
            kind: RAW_EVENT_ENTER,
            rule_id,
            start: location,
            end: 0,
        }
    }

    #[inline]
    const fn exit(rule_id: usize, start: Location, end: Location) -> Self {
        Self {
            kind: RAW_EVENT_EXIT,
            rule_id,
            start,
            end,
        }
    }
}

#[repr(C)]
struct JitContext {
    input_ptr: *const u8,
    input_len: usize,
    events_data: *mut RawEvent,
    events_len: usize,
    events_cap: usize,
    events_vec: *mut Vec<RawEvent>,
    furthest_error: usize,
    expected_ptr: *mut Vec<usize>,
    in_negative_lookahead: usize,
}

unsafe extern "C" fn bunce_events_grow(ctx: *mut JitContext) {
    unsafe {
        let c = &mut *ctx;
        let vec = &mut *c.events_vec;
        vec.set_len(c.events_len);
        let extra = vec.len().max(64);
        vec.reserve(extra);
        c.events_data = vec.as_mut_ptr();
        c.events_cap = vec.capacity();
    }
}

unsafe extern "C" fn bunce_record_failure(ctx: *mut JitContext, pos: usize) {
    unsafe {
        let c = &mut *ctx;
        if c.in_negative_lookahead == 0 && pos > c.furthest_error {
            c.furthest_error = pos;
            (*c.expected_ptr).clear();
        }
    }
}

unsafe extern "C" fn bunce_record_label(ctx: *mut JitContext, pos: usize, label_id: usize) {
    unsafe {
        let c = &mut *ctx;
        if c.in_negative_lookahead != 0 {
            return;
        }
        let expected = &mut *c.expected_ptr;
        if pos > c.furthest_error {
            c.furthest_error = pos;
            expected.clear();
            expected.push(label_id);
        } else if pos == c.furthest_error && !expected.contains(&label_id) {
            expected.push(label_id);
        }
    }
}

unsafe extern "C" fn bunce_decode_utf8(
    ctx: *mut JitContext,
    pos: usize,
    out_char: *mut u32,
) -> isize {
    unsafe {
        let c = &*ctx;
        if pos >= c.input_len {
            return -1;
        }
        let input = std::slice::from_raw_parts(c.input_ptr, c.input_len);
        let rest = &input[pos..];
        let first = rest[0];
        let width = match first {
            0x00..=0x7F => 1,
            0xC2..=0xDF => 2,
            0xE0..=0xEF => 3,
            0xF0..=0xF4 => 4,
            _ => return -1,
        };
        if rest.len() < width {
            return -1;
        }
        match std::str::from_utf8(&rest[..width]) {
            Ok(s) => {
                if let Some(ch) = s.chars().next() {
                    *out_char = ch as u32;
                    (pos + width) as isize
                } else {
                    -1
                }
            }
            Err(_) => -1,
        }
    }
}

unsafe extern "C" fn bunce_match_bytes(
    ctx: *mut JitContext,
    pos: usize,
    pat_ptr: *const u8,
    pat_len: usize,
) -> isize {
    unsafe {
        let c = &*ctx;
        if pos + pat_len > c.input_len {
            return -1;
        }
        let input = std::slice::from_raw_parts(c.input_ptr.add(pos), pat_len);
        let pat = std::slice::from_raw_parts(pat_ptr, pat_len);
        if input == pat {
            (pos + pat_len) as isize
        } else {
            -1
        }
    }
}

// ---------------------------------------------------------------------------
// Cranelift IR compiler
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct RuntimeFuncs {
    events_grow: FuncId,
    record_failure: FuncId,
    record_label: FuncId,
    decode_utf8: FuncId,
    match_bytes: FuncId,
}

fn compile_parser<N: Display + Hash + Eq + Clone>(
    parser: &ParserSet<N>,
    entry: &N,
    opt_level: OptLevel,
) -> Result<JitProgram<N>, JitError<N>> {
    let mut flag_builder = settings::builder();
    flag_builder
        .set("opt_level", opt_level.as_cranelift_str())
        .map_err(|e| JitError::Cranelift(e.to_string()))?;
    flag_builder
        .set("use_colocated_libcalls", "false")
        .map_err(|e| JitError::Cranelift(e.to_string()))?;
    flag_builder
        .set("is_pic", "false")
        .map_err(|e| JitError::Cranelift(e.to_string()))?;

    let isa_builder =
        cranelift_native::builder().map_err(|msg| JitError::Cranelift(msg.to_string()))?;
    let isa = isa_builder
        .finish(settings::Flags::new(flag_builder))
        .map_err(|e| JitError::Cranelift(e.to_string()))?;

    let mut jit_builder = JITBuilder::with_isa(isa, cranelift_module::default_libcall_names());
    jit_builder.symbol("bunce_events_grow", bunce_events_grow as *const u8);
    jit_builder.symbol("bunce_record_failure", bunce_record_failure as *const u8);
    jit_builder.symbol("bunce_record_label", bunce_record_label as *const u8);
    jit_builder.symbol("bunce_decode_utf8", bunce_decode_utf8 as *const u8);
    jit_builder.symbol("bunce_match_bytes", bunce_match_bytes as *const u8);

    let mut module = JITModule::new(jit_builder);
    let target_config = module.target_config();
    let ptr_ty = target_config.pointer_type();

    let runtime = declare_runtime(&mut module, ptr_ty)?;

    // Assign stable indices and Cranelift FuncIds to every rule.
    let mut rules: Vec<N> = Vec::with_capacity(parser.len());
    let mut rule_ids: HashMap<N, usize> = HashMap::with_capacity(parser.len());
    let mut rule_funcs: Vec<FuncId> = Vec::with_capacity(parser.len());

    let mut rule_sig = module.make_signature();
    rule_sig.params.push(AbiParam::new(ptr_ty)); // ctx
    rule_sig.params.push(AbiParam::new(ptr_ty)); // pos
    rule_sig.params.push(AbiParam::new(types::I8)); // emit
    rule_sig.returns.push(AbiParam::new(ptr_ty)); // new_pos or -1

    for (idx, (name, _)) in parser.rules().enumerate() {
        let fn_name = format!("bunce_rule_{idx}");
        let func_id = module
            .declare_function(&fn_name, Linkage::Local, &rule_sig)
            .map_err(|e| JitError::Cranelift(e.to_string()))?;
        rules.push(name.clone());
        rule_ids.insert(name.clone(), idx);
        rule_funcs.push(func_id);
    }

    let mut literals: Vec<Box<[u8]>> = Vec::new();
    let mut labels: Vec<String> = Vec::new();
    let mut label_ids: HashMap<String, usize> = HashMap::new();
    let mut builder_ctx = FunctionBuilderContext::new();
    let mut ctx = module.make_context();

    for (idx, name) in rules.iter().enumerate() {
        let node = parser
            .get_rule(name)
            .ok_or_else(|| JitError::Cranelift(format!("missing rule '{name}'")))?;

        ctx.func = Function::with_name_signature(
            cranelift_codegen::ir::UserFuncName::user(0, idx as u32),
            rule_sig.clone(),
        );

        {
            let mut builder = FunctionBuilder::new(&mut ctx.func, &mut builder_ctx);
            let entry_block = builder.create_block();
            builder.append_block_params_for_function_params(entry_block);
            builder.switch_to_block(entry_block);
            builder.seal_block(entry_block);

            let ctx_val = builder.block_params(entry_block)[0];
            let pos_val = builder.block_params(entry_block)[1];
            let emit_param = builder.block_params(entry_block)[2];

            let mut compiler = RuleCompiler {
                module: &mut module,
                builder: &mut builder,
                ptr_ty,
                ctx_val,
                runtime,
                rule_ids: &rule_ids,
                rule_funcs: &rule_funcs,
                literals: &mut literals,
                labels: &mut labels,
                label_ids: &mut label_ids,
                func_refs: HashMap::new(),
            };

            let result = compiler.compile_rule_body(idx, node, pos_val, emit_param);
            compiler.builder.ins().return_(&[result]);
            drop(compiler);
            builder.finalize(target_config);
        }

        module
            .define_function(rule_funcs[idx], &mut ctx)
            .map_err(|e| JitError::Cranelift(e.to_string()))?;
        module.clear_context(&mut ctx);
    }

    let mut all_funcs: Vec<FuncId> = rule_funcs.clone();
    let plan = {
        let mut plan_builder = PlanBuilder {
            parser,
            module: &mut module,
            target_config,
            ptr_ty,
            rule_sig: &rule_sig,
            runtime,
            rule_ids: &rule_ids,
            rule_funcs: &rule_funcs,
            all_funcs: &mut all_funcs,
            literals: &mut literals,
            labels: &mut labels,
            label_ids: &mut label_ids,
            builder_ctx: &mut builder_ctx,
            ctx: &mut ctx,
            visiting: HashSet::new(),
        };
        plan_builder.build_entry(entry)?
    };

    module
        .finalize_definitions()
        .map_err(|e| JitError::Cranelift(e.to_string()))?;

    let fns: Vec<EntryFn> = all_funcs
        .iter()
        .map(|&fid| {
            let ptr = module.get_finalized_function(fid);
            // SAFETY: every function in `all_funcs` was compiled with `rule_sig` (`EntryFn`).
            unsafe { std::mem::transmute::<*const u8, EntryFn>(ptr) }
        })
        .collect();

    Ok(JitProgram {
        _module: module,
        _literals: literals,
        rules,
        labels,
        fns,
        plan,
    })
}

struct PlanBuilder<'a, N: Display + Hash> {
    parser: &'a ParserSet<N>,
    module: &'a mut JITModule,
    target_config: cranelift_codegen::isa::TargetFrontendConfig,
    ptr_ty: types::Type,
    rule_sig: &'a cranelift_codegen::ir::Signature,
    runtime: RuntimeFuncs,
    rule_ids: &'a HashMap<N, usize>,
    rule_funcs: &'a [FuncId],
    all_funcs: &'a mut Vec<FuncId>,
    literals: &'a mut Vec<Box<[u8]>>,
    labels: &'a mut Vec<String>,
    label_ids: &'a mut HashMap<String, usize>,
    builder_ctx: &'a mut FunctionBuilderContext,
    ctx: &'a mut cranelift_codegen::Context,
    visiting: HashSet<usize>,
}

impl<'a, N: Display + Hash + Eq> PlanBuilder<'a, N> {
    fn intern_label(&mut self, label: &str) -> usize {
        if let Some(&id) = self.label_ids.get(label) {
            return id;
        }
        let id = self.labels.len();
        self.labels.push(label.to_owned());
        self.label_ids.insert(label.to_owned(), id);
        id
    }

    fn get_or_compile_node(&mut self, node: &Node<N>) -> Result<usize, JitError<N>> {
        if let Combinator::RuleRef(target) = &node.kind {
            return Ok(self.rule_ids[target]);
        }
        let chunk_idx = self.all_funcs.len();
        let fn_name = format!("bunce_chunk_{chunk_idx}");
        let func_id = self
            .module
            .declare_function(&fn_name, Linkage::Local, self.rule_sig)
            .map_err(|e| JitError::Cranelift(e.to_string()))?;

        self.ctx.func = Function::with_name_signature(
            cranelift_codegen::ir::UserFuncName::user(0, chunk_idx as u32),
            self.rule_sig.clone(),
        );
        {
            let mut builder = FunctionBuilder::new(&mut self.ctx.func, self.builder_ctx);
            let entry_block = builder.create_block();
            builder.append_block_params_for_function_params(entry_block);
            builder.switch_to_block(entry_block);
            builder.seal_block(entry_block);

            let ctx_val = builder.block_params(entry_block)[0];
            let pos_val = builder.block_params(entry_block)[1];
            let emit_param = builder.block_params(entry_block)[2];

            let mut compiler = RuleCompiler {
                module: self.module,
                builder: &mut builder,
                ptr_ty: self.ptr_ty,
                ctx_val,
                runtime: self.runtime,
                rule_ids: self.rule_ids,
                rule_funcs: self.rule_funcs,
                literals: self.literals,
                labels: self.labels,
                label_ids: self.label_ids,
                func_refs: HashMap::new(),
            };
            let result = compiler.compile_node(node, pos_val, EmitMode::Dynamic(emit_param));
            compiler.builder.ins().return_(&[result]);
            drop(compiler);
            builder.finalize(self.target_config);
        }

        self.module
            .define_function(func_id, self.ctx)
            .map_err(|e| JitError::Cranelift(e.to_string()))?;
        self.module.clear_context(self.ctx);
        self.all_funcs.push(func_id);
        Ok(chunk_idx)
    }

    fn build_entry(&mut self, entry: &N) -> Result<StreamStep, JitError<N>> {
        let entry_id = self.rule_ids[entry];
        let node = self
            .parser
            .get_rule(entry)
            .ok_or_else(|| JitError::Cranelift(format!("missing rule '{entry}'")))?;
        if !node.exported {
            return Ok(StreamStep::Call {
                fn_idx: entry_id,
                emit: false,
            });
        }
        self.visiting.insert(entry_id);
        let inner = self.build_combinator(&node.kind, node)?;
        self.visiting.remove(&entry_id);
        Ok(StreamStep::Rule {
            rule_id: entry_id,
            emit: true,
            inner: Box::new(inner),
        })
    }

    fn build_node(&mut self, node: &Node<N>) -> Result<StreamStep, JitError<N>> {
        if !node.exported {
            let fn_idx = self.get_or_compile_node(node)?;
            return Ok(StreamStep::Call {
                fn_idx,
                emit: false,
            });
        }
        self.build_combinator(&node.kind, node)
    }

    fn build_combinator(
        &mut self,
        combinator: &Combinator<N>,
        node: &Node<N>,
    ) -> Result<StreamStep, JitError<N>> {
        match combinator {
            Combinator::RuleRef(target) => {
                let target_id = self.rule_ids[target];
                if self.visiting.contains(&target_id) {
                    return Ok(StreamStep::Call {
                        fn_idx: target_id,
                        emit: true,
                    });
                }
                let target_node = self
                    .parser
                    .get_rule(target)
                    .ok_or_else(|| JitError::Cranelift(format!("missing rule '{target}'")))?;
                if !target_node.exported {
                    return Ok(StreamStep::Call {
                        fn_idx: target_id,
                        emit: false,
                    });
                }
                self.visiting.insert(target_id);
                let inner = self.build_combinator(&target_node.kind, target_node)?;
                self.visiting.remove(&target_id);
                Ok(StreamStep::Rule {
                    rule_id: target_id,
                    emit: true,
                    inner: Box::new(inner),
                })
            }
            Combinator::Sequence(children) => {
                let mut steps = Vec::with_capacity(children.len());
                for child in children {
                    steps.push(self.build_node(child)?);
                }
                Ok(StreamStep::Sequence(steps))
            }
            Combinator::Choice(branches) if branches.len() > 1 => {
                let mut prefix_calls = Vec::with_capacity(branches.len() - 1);
                for branch in &branches[..branches.len() - 1] {
                    let fn_idx = self.get_or_compile_node(branch)?;
                    prefix_calls.push((fn_idx, branch.exported));
                }
                let last = self.build_node(&branches[branches.len() - 1])?;
                Ok(StreamStep::Choice {
                    prefix_calls,
                    last: Box::new(last),
                })
            }
            Combinator::Choice(branches) if branches.len() == 1 => self.build_node(&branches[0]),
            Combinator::ZeroOrMore(inner) => {
                let body_fn = self.get_or_compile_node(inner)?;
                Ok(StreamStep::ZeroOrMore {
                    body_fn,
                    emit: inner.exported,
                })
            }
            Combinator::OneOrMore(inner) => {
                let first = self.build_node(inner)?;
                let body_fn = self.get_or_compile_node(inner)?;
                Ok(StreamStep::OneOrMore {
                    first: Box::new(first),
                    body_fn,
                    emit: inner.exported,
                })
            }
            Combinator::Repeat {
                node: inner,
                min,
                max,
            } => {
                let body_fn = self.get_or_compile_node(inner)?;
                Ok(StreamStep::Repeat {
                    body_fn,
                    min: *min,
                    max: *max,
                    emit: inner.exported,
                })
            }
            Combinator::RepeatUntil { node: inner, until } => {
                let body_fn = self.get_or_compile_node(inner)?;
                let until_fn = self.get_or_compile_node(until)?;
                Ok(StreamStep::RepeatUntil {
                    body_fn,
                    until_fn,
                    emit: inner.exported,
                })
            }
            Combinator::Label { node: inner, label } => {
                let label_id = self.intern_label(label);
                let inner_step = self.build_node(inner)?;
                Ok(StreamStep::Label {
                    inner: Box::new(inner_step),
                    label_id,
                })
            }
            _ => {
                let fn_idx = self.get_or_compile_node(node)?;
                Ok(StreamStep::Call { fn_idx, emit: true })
            }
        }
    }
}

fn declare_runtime<N: Display + Hash>(
    module: &mut JITModule,
    ptr_ty: types::Type,
) -> Result<RuntimeFuncs, JitError<N>> {
    let mut decl = |name: &str, params: &[types::Type], ret: Option<types::Type>| {
        let mut sig = module.make_signature();
        for &p in params {
            sig.params.push(AbiParam::new(p));
        }
        if let Some(r) = ret {
            sig.returns.push(AbiParam::new(r));
        }
        module
            .declare_function(name, Linkage::Import, &sig)
            .map_err(|e| JitError::Cranelift(e.to_string()))
    };

    Ok(RuntimeFuncs {
        events_grow: decl("bunce_events_grow", &[ptr_ty], None)?,
        record_failure: decl("bunce_record_failure", &[ptr_ty, ptr_ty], None)?,
        record_label: decl("bunce_record_label", &[ptr_ty, ptr_ty, ptr_ty], None)?,
        decode_utf8: decl("bunce_decode_utf8", &[ptr_ty, ptr_ty, ptr_ty], Some(ptr_ty))?,
        match_bytes: decl(
            "bunce_match_bytes",
            &[ptr_ty, ptr_ty, ptr_ty, ptr_ty],
            Some(ptr_ty),
        )?,
    })
}

#[derive(Clone, Copy)]
enum EmitMode {
    Silent,
    Dynamic(Value),
}

struct RuleCompiler<'a, 'b, N: Display + Hash> {
    module: &'a mut JITModule,
    builder: &'a mut FunctionBuilder<'b>,
    ptr_ty: types::Type,
    ctx_val: Value,
    runtime: RuntimeFuncs,
    rule_ids: &'a HashMap<N, usize>,
    rule_funcs: &'a [FuncId],
    literals: &'a mut Vec<Box<[u8]>>,
    labels: &'a mut Vec<String>,
    label_ids: &'a mut HashMap<String, usize>,
    func_refs: HashMap<FuncId, cranelift_codegen::ir::FuncRef>,
}

impl<'a, 'b, N: Display + Hash + Eq> RuleCompiler<'a, 'b, N> {
    fn func_ref(&mut self, id: FuncId) -> cranelift_codegen::ir::FuncRef {
        if let Some(&fref) = self.func_refs.get(&id) {
            return fref;
        }
        let fref = self.module.declare_func_in_func(id, self.builder.func);
        self.func_refs.insert(id, fref);
        fref
    }

    fn call_events_len(&mut self) -> Value {
        self.builder.ins().load(
            self.ptr_ty,
            MachMemFlags::trusted(),
            self.ctx_val,
            offset_of!(JitContext, events_len) as i32,
        )
    }

    fn call_events_truncate(&mut self, len: Value) {
        self.builder.ins().store(
            MachMemFlags::trusted(),
            len,
            self.ctx_val,
            offset_of!(JitContext, events_len) as i32,
        );
    }

    fn call_record_failure(&mut self, pos: Value) {
        let neg = self.builder.ins().load(
            self.ptr_ty,
            MachMemFlags::trusted(),
            self.ctx_val,
            offset_of!(JitContext, in_negative_lookahead) as i32,
        );
        let zero = self.builder.ins().iconst(self.ptr_ty, 0);
        let not_neg = self.builder.ins().icmp(IntCC::Equal, neg, zero);
        let furthest = self.builder.ins().load(
            self.ptr_ty,
            MachMemFlags::trusted(),
            self.ctx_val,
            offset_of!(JitContext, furthest_error) as i32,
        );
        let further = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThan, pos, furthest);
        let should_record = self.builder.ins().band(not_neg, further);

        let record_block = self.builder.create_block();
        let cont = self.builder.create_block();
        self.builder
            .ins()
            .brif(should_record, record_block, &[], cont, &[]);

        self.builder.switch_to_block(record_block);
        self.builder.seal_block(record_block);
        let fref = self.func_ref(self.runtime.record_failure);
        self.builder.ins().call(fref, &[self.ctx_val, pos]);
        self.builder.ins().jump(cont, &[]);

        self.builder.switch_to_block(cont);
        self.builder.seal_block(cont);
    }

    fn intern_label(&mut self, label: &str) -> usize {
        if let Some(&id) = self.label_ids.get(label) {
            return id;
        }
        let id = self.labels.len();
        self.labels.push(label.to_owned());
        self.label_ids.insert(label.to_owned(), id);
        id
    }

    fn call_record_label(&mut self, pos: Value, label_id: usize) {
        let fref = self.func_ref(self.runtime.record_label);
        let lid = self.builder.ins().iconst(self.ptr_ty, label_id as i64);
        self.builder.ins().call(fref, &[self.ctx_val, pos, lid]);
    }

    fn call_set_neg(&mut self, delta: i64) {
        let cur = self.builder.ins().load(
            self.ptr_ty,
            MachMemFlags::trusted(),
            self.ctx_val,
            offset_of!(JitContext, in_negative_lookahead) as i32,
        );
        let next = self.builder.ins().iadd_imm_s(cur, delta);
        self.builder.ins().store(
            MachMemFlags::trusted(),
            next,
            self.ctx_val,
            offset_of!(JitContext, in_negative_lookahead) as i32,
        );
    }

    fn emit_raw_event_if(
        &mut self,
        emit: EmitMode,
        kind: usize,
        rule_id: Value,
        start: Value,
        end: Value,
    ) {
        let EmitMode::Dynamic(emit_val) = emit else {
            return;
        };
        let do_emit = self.builder.create_block();
        let grow_block = self.builder.create_block();
        let write_block = self.builder.create_block();
        let cont = self.builder.create_block();
        self.builder.ins().brif(emit_val, do_emit, &[], cont, &[]);

        self.builder.switch_to_block(do_emit);
        self.builder.seal_block(do_emit);
        let len = self.builder.ins().load(
            self.ptr_ty,
            MachMemFlags::trusted(),
            self.ctx_val,
            offset_of!(JitContext, events_len) as i32,
        );
        let cap = self.builder.ins().load(
            self.ptr_ty,
            MachMemFlags::trusted(),
            self.ctx_val,
            offset_of!(JitContext, events_cap) as i32,
        );
        let need_grow = self.builder.ins().icmp(IntCC::Equal, len, cap);
        self.builder
            .ins()
            .brif(need_grow, grow_block, &[], write_block, &[]);

        self.builder.switch_to_block(grow_block);
        self.builder.seal_block(grow_block);
        let grow_fref = self.func_ref(self.runtime.events_grow);
        self.builder.ins().call(grow_fref, &[self.ctx_val]);
        self.builder.ins().jump(write_block, &[]);

        self.builder.switch_to_block(write_block);
        self.builder.seal_block(write_block);
        let data = self.builder.ins().load(
            self.ptr_ty,
            MachMemFlags::trusted(),
            self.ctx_val,
            offset_of!(JitContext, events_data) as i32,
        );
        let stride = self
            .builder
            .ins()
            .iconst(self.ptr_ty, std::mem::size_of::<RawEvent>() as i64);
        let byte_off = self.builder.ins().imul(len, stride);
        let slot = self.builder.ins().iadd(data, byte_off);
        let kind_val = self.builder.ins().iconst(self.ptr_ty, kind as i64);
        self.builder.ins().store(
            MachMemFlags::trusted(),
            kind_val,
            slot,
            offset_of!(RawEvent, kind) as i32,
        );
        self.builder.ins().store(
            MachMemFlags::trusted(),
            rule_id,
            slot,
            offset_of!(RawEvent, rule_id) as i32,
        );
        self.builder.ins().store(
            MachMemFlags::trusted(),
            start,
            slot,
            offset_of!(RawEvent, start) as i32,
        );
        self.builder.ins().store(
            MachMemFlags::trusted(),
            end,
            slot,
            offset_of!(RawEvent, end) as i32,
        );
        let next_len = self.builder.ins().iadd_imm_s(len, 1);
        self.builder.ins().store(
            MachMemFlags::trusted(),
            next_len,
            self.ctx_val,
            offset_of!(JitContext, events_len) as i32,
        );
        self.builder.ins().jump(cont, &[]);

        self.builder.switch_to_block(cont);
        self.builder.seal_block(cont);
    }

    fn emit_enter_if(&mut self, emit: EmitMode, rule_id: usize, pos: Value) {
        if matches!(emit, EmitMode::Silent) {
            return;
        }
        let rid = self.builder.ins().iconst(self.ptr_ty, rule_id as i64);
        let zero = self.builder.ins().iconst(self.ptr_ty, 0);
        self.emit_raw_event_if(emit, RAW_EVENT_ENTER, rid, pos, zero);
    }

    fn emit_exit_if(&mut self, emit: EmitMode, rule_id: usize, start: Value, end: Value) {
        if matches!(emit, EmitMode::Silent) {
            return;
        }
        let rid = self.builder.ins().iconst(self.ptr_ty, rule_id as i64);
        self.emit_raw_event_if(emit, RAW_EVENT_EXIT, rid, start, end);
    }

    fn emit_token_if(&mut self, emit: EmitMode, start: Value, end: Value) {
        if matches!(emit, EmitMode::Silent) {
            return;
        }
        let zero = self.builder.ins().iconst(self.ptr_ty, 0);
        self.emit_raw_event_if(emit, RAW_EVENT_TOKEN, zero, start, end);
    }

    fn compile_rule_body(
        &mut self,
        rule_id: usize,
        node: &Node<N>,
        pos: Value,
        emit_param: Value,
    ) -> Value {
        let emit = if node.exported {
            EmitMode::Dynamic(emit_param)
        } else {
            EmitMode::Silent
        };

        let saved_events = match emit {
            EmitMode::Dynamic(_) => Some(self.call_events_len()),
            EmitMode::Silent => None,
        };

        self.emit_enter_if(emit, rule_id, pos);
        let end = self.compile_combinator(&node.kind, pos, emit);

        let zero = self.builder.ins().iconst(self.ptr_ty, 0);
        let ok = self
            .builder
            .ins()
            .icmp(IntCC::SignedGreaterThanOrEqual, end, zero);

        let ok_block = self.builder.create_block();
        let fail_block = self.builder.create_block();
        let merge_block = self.builder.create_block();
        self.builder.append_block_param(merge_block, self.ptr_ty);

        self.builder.ins().brif(ok, ok_block, &[], fail_block, &[]);

        self.builder.switch_to_block(ok_block);
        self.builder.seal_block(ok_block);
        self.emit_exit_if(emit, rule_id, pos, end);
        self.builder.ins().jump(merge_block, &[end.into()]);

        self.builder.switch_to_block(fail_block);
        self.builder.seal_block(fail_block);
        if let Some(saved) = saved_events {
            self.call_events_truncate(saved);
        }
        let neg1 = self.builder.ins().iconst(self.ptr_ty, -1);
        self.builder.ins().jump(merge_block, &[neg1.into()]);

        self.builder.switch_to_block(merge_block);
        self.builder.seal_block(merge_block);
        self.builder.block_params(merge_block)[0]
    }

    fn compile_node(&mut self, node: &Node<N>, pos: Value, emit: EmitMode) -> Value {
        let child_emit = if node.exported {
            emit
        } else {
            EmitMode::Silent
        };
        self.compile_combinator(&node.kind, pos, child_emit)
    }

    fn compile_combinator(
        &mut self,
        combinator: &Combinator<N>,
        pos: Value,
        emit: EmitMode,
    ) -> Value {
        match combinator {
            Combinator::Empty => pos,
            Combinator::Eof => {
                let input_len = self.load_input_len();
                let at_eof = self.builder.ins().icmp(IntCC::Equal, pos, input_len);
                let ok_block = self.builder.create_block();
                let fail_block = self.builder.create_block();
                let merge = self.builder.create_block();
                self.builder.append_block_param(merge, self.ptr_ty);

                self.builder
                    .ins()
                    .brif(at_eof, ok_block, &[], fail_block, &[]);

                self.builder.switch_to_block(ok_block);
                self.builder.seal_block(ok_block);
                self.builder.ins().jump(merge, &[pos.into()]);

                self.builder.switch_to_block(fail_block);
                self.builder.seal_block(fail_block);
                self.call_record_failure(pos);
                let neg1 = self.builder.ins().iconst(self.ptr_ty, -1);
                self.builder.ins().jump(merge, &[neg1.into()]);

                self.builder.switch_to_block(merge);
                self.builder.seal_block(merge);
                self.builder.block_params(merge)[0]
            }
            Combinator::Atom(atom) => {
                let end = self.compile_atom(atom, pos);
                let zero = self.builder.ins().iconst(self.ptr_ty, 0);
                let ok = self
                    .builder
                    .ins()
                    .icmp(IntCC::SignedGreaterThanOrEqual, end, zero);

                let ok_block = self.builder.create_block();
                let fail_block = self.builder.create_block();
                let merge = self.builder.create_block();
                self.builder.append_block_param(merge, self.ptr_ty);

                self.builder.ins().brif(ok, ok_block, &[], fail_block, &[]);

                self.builder.switch_to_block(ok_block);
                self.builder.seal_block(ok_block);
                self.emit_token_if(emit, pos, end);
                self.builder.ins().jump(merge, &[end.into()]);

                self.builder.switch_to_block(fail_block);
                self.builder.seal_block(fail_block);
                self.call_record_failure(pos);
                let neg1 = self.builder.ins().iconst(self.ptr_ty, -1);
                self.builder.ins().jump(merge, &[neg1.into()]);

                self.builder.switch_to_block(merge);
                self.builder.seal_block(merge);
                self.builder.block_params(merge)[0]
            }
            Combinator::RuleRef(target) => {
                let target_id = self.rule_ids[target];
                let func_id = self.rule_funcs[target_id];
                let fref = self.func_ref(func_id);
                let emit_arg = match emit {
                    EmitMode::Silent => self.builder.ins().iconst(types::I8, 0),
                    EmitMode::Dynamic(v) => v,
                };
                let call = self.builder.ins().call(fref, &[self.ctx_val, pos, emit_arg]);
                self.builder.inst_results(call)[0]
            }
            Combinator::Sequence(children) => {
                if children.is_empty() {
                    return pos;
                }
                let saved_events = match emit {
                    EmitMode::Dynamic(_) => Some(self.call_events_len()),
                    EmitMode::Silent => None,
                };
                let fail_block = self.builder.create_block();
                let merge = self.builder.create_block();
                self.builder.append_block_param(merge, self.ptr_ty);

                let mut cursor = pos;
                for child in children {
                    let next = self.compile_node(child, cursor, emit);
                    let zero = self.builder.ins().iconst(self.ptr_ty, 0);
                    let ok = self
                        .builder
                        .ins()
                        .icmp(IntCC::SignedGreaterThanOrEqual, next, zero);
                    let next_block = self.builder.create_block();
                    self.builder
                        .ins()
                        .brif(ok, next_block, &[], fail_block, &[]);

                    self.builder.switch_to_block(next_block);
                    self.builder.seal_block(next_block);
                    cursor = next;
                }
                self.builder.ins().jump(merge, &[cursor.into()]);

                self.builder.switch_to_block(fail_block);
                self.builder.seal_block(fail_block);
                if let Some(saved) = saved_events {
                    self.call_events_truncate(saved);
                }
                let neg1 = self.builder.ins().iconst(self.ptr_ty, -1);
                self.builder.ins().jump(merge, &[neg1.into()]);

                self.builder.switch_to_block(merge);
                self.builder.seal_block(merge);
                self.builder.block_params(merge)[0]
            }
            Combinator::Choice(branches) => {
                if branches.is_empty() {
                    return self.builder.ins().iconst(self.ptr_ty, -1);
                }
                let merge = self.builder.create_block();
                self.builder.append_block_param(merge, self.ptr_ty);

                for branch in branches {
                    let saved_events = match emit {
                        EmitMode::Dynamic(_) => Some(self.call_events_len()),
                        EmitMode::Silent => None,
                    };
                    let next = self.compile_node(branch, pos, emit);
                    let zero = self.builder.ins().iconst(self.ptr_ty, 0);
                    let ok = self
                        .builder
                        .ins()
                        .icmp(IntCC::SignedGreaterThanOrEqual, next, zero);
                    let try_next = self.builder.create_block();
                    self.builder
                        .ins()
                        .brif(ok, merge, &[next.into()], try_next, &[]);

                    self.builder.switch_to_block(try_next);
                    self.builder.seal_block(try_next);
                    if let Some(saved) = saved_events {
                        self.call_events_truncate(saved);
                    }
                }

                let neg1 = self.builder.ins().iconst(self.ptr_ty, -1);
                self.builder.ins().jump(merge, &[neg1.into()]);

                self.builder.switch_to_block(merge);
                self.builder.seal_block(merge);
                self.builder.block_params(merge)[0]
            }
            Combinator::Optional(inner) => {
                let saved_events = match emit {
                    EmitMode::Dynamic(_) => Some(self.call_events_len()),
                    EmitMode::Silent => None,
                };
                let next = self.compile_node(inner, pos, emit);
                let zero = self.builder.ins().iconst(self.ptr_ty, 0);
                let ok = self
                    .builder
                    .ins()
                    .icmp(IntCC::SignedGreaterThanOrEqual, next, zero);

                let fail_block = self.builder.create_block();
                let merge = self.builder.create_block();
                self.builder.append_block_param(merge, self.ptr_ty);

                self.builder
                    .ins()
                    .brif(ok, merge, &[next.into()], fail_block, &[]);

                self.builder.switch_to_block(fail_block);
                self.builder.seal_block(fail_block);
                if let Some(saved) = saved_events {
                    self.call_events_truncate(saved);
                }
                self.builder.ins().jump(merge, &[pos.into()]);

                self.builder.switch_to_block(merge);
                self.builder.seal_block(merge);
                self.builder.block_params(merge)[0]
            }
            Combinator::ZeroOrMore(inner) => self.compile_zero_or_more(inner, pos, emit),
            Combinator::OneOrMore(inner) => {
                let saved_first = match emit {
                    EmitMode::Dynamic(_) => Some(self.call_events_len()),
                    EmitMode::Silent => None,
                };
                let first = self.compile_node(inner, pos, emit);
                let zero = self.builder.ins().iconst(self.ptr_ty, 0);
                let ok = self
                    .builder
                    .ins()
                    .icmp(IntCC::SignedGreaterThanOrEqual, first, zero);

                let after_first = self.builder.create_block();
                let fail_block = self.builder.create_block();
                let merge = self.builder.create_block();
                self.builder.append_block_param(merge, self.ptr_ty);

                self.builder
                    .ins()
                    .brif(ok, after_first, &[], fail_block, &[]);

                self.builder.switch_to_block(after_first);
                self.builder.seal_block(after_first);
                let made_progress = self
                    .builder
                    .ins()
                    .icmp(IntCC::SignedGreaterThan, first, pos);
                let loop_start = self.builder.create_block();
                self.builder.ins().brif(
                    made_progress,
                    loop_start,
                    &[],
                    merge,
                    &[first.into()],
                );

                self.builder.switch_to_block(loop_start);
                self.builder.seal_block(loop_start);
                let final_pos = self.compile_zero_or_more(inner, first, emit);
                self.builder.ins().jump(merge, &[final_pos.into()]);

                self.builder.switch_to_block(fail_block);
                self.builder.seal_block(fail_block);
                if let Some(saved) = saved_first {
                    self.call_events_truncate(saved);
                }
                let neg1 = self.builder.ins().iconst(self.ptr_ty, -1);
                self.builder.ins().jump(merge, &[neg1.into()]);

                self.builder.switch_to_block(merge);
                self.builder.seal_block(merge);
                self.builder.block_params(merge)[0]
            }
            Combinator::Repeat { node, min, max } => {
                self.compile_repeat(node, *min, *max, pos, emit)
            }
            Combinator::And(inner) => {
                let next = self.compile_node(inner, pos, EmitMode::Silent);
                let zero = self.builder.ins().iconst(self.ptr_ty, 0);
                let ok = self
                    .builder
                    .ins()
                    .icmp(IntCC::SignedGreaterThanOrEqual, next, zero);
                let neg1 = self.builder.ins().iconst(self.ptr_ty, -1);
                self.builder.ins().select(ok, pos, neg1)
            }
            Combinator::Not(inner) => {
                self.call_set_neg(1);
                let next = self.compile_node(inner, pos, EmitMode::Silent);
                self.call_set_neg(-1);

                let zero = self.builder.ins().iconst(self.ptr_ty, 0);
                let matched = self
                    .builder
                    .ins()
                    .icmp(IntCC::SignedGreaterThanOrEqual, next, zero);

                let fail_block = self.builder.create_block();
                let merge = self.builder.create_block();
                self.builder.append_block_param(merge, self.ptr_ty);

                self.builder
                    .ins()
                    .brif(matched, fail_block, &[], merge, &[pos.into()]);

                self.builder.switch_to_block(fail_block);
                self.builder.seal_block(fail_block);
                self.call_record_failure(pos);
                let neg1 = self.builder.ins().iconst(self.ptr_ty, -1);
                self.builder.ins().jump(merge, &[neg1.into()]);

                self.builder.switch_to_block(merge);
                self.builder.seal_block(merge);
                self.builder.block_params(merge)[0]
            }
            Combinator::Eventually(target) => {
                let saved_events = match emit {
                    EmitMode::Dynamic(_) => Some(self.call_events_len()),
                    EmitMode::Silent => None,
                };
                self.call_set_neg(1);

                let loop_header = self.builder.create_block();
                self.builder.append_block_param(loop_header, self.ptr_ty);
                let merge = self.builder.create_block();
                self.builder.append_block_param(merge, self.ptr_ty);

                self.builder.ins().jump(loop_header, &[pos.into()]);

                self.builder.switch_to_block(loop_header);
                let cursor = self.builder.block_params(loop_header)[0];

                let end = self.compile_node(target, cursor, emit);
                let zero = self.builder.ins().iconst(self.ptr_ty, 0);
                let ok = self
                    .builder
                    .ins()
                    .icmp(IntCC::SignedGreaterThanOrEqual, end, zero);

                let found_block = self.builder.create_block();
                let miss_block = self.builder.create_block();
                self.builder
                    .ins()
                    .brif(ok, found_block, &[], miss_block, &[]);

                self.builder.switch_to_block(found_block);
                self.builder.seal_block(found_block);
                self.call_set_neg(-1);
                self.builder.ins().jump(merge, &[end.into()]);

                self.builder.switch_to_block(miss_block);
                self.builder.seal_block(miss_block);
                if let Some(saved) = saved_events {
                    self.call_events_truncate(saved);
                }
                let input_len = self.load_input_len();
                let can_advance = self
                    .builder
                    .ins()
                    .icmp(IntCC::UnsignedLessThan, cursor, input_len);
                let one = self.builder.ins().iconst(self.ptr_ty, 1);
                let next_cursor = self.builder.ins().iadd(cursor, one);
                let fail_block = self.builder.create_block();
                self.builder.ins().brif(
                    can_advance,
                    loop_header,
                    &[next_cursor.into()],
                    fail_block,
                    &[],
                );
                self.builder.seal_block(loop_header);

                self.builder.switch_to_block(fail_block);
                self.builder.seal_block(fail_block);
                self.call_set_neg(-1);
                self.call_record_failure(pos);
                let neg1 = self.builder.ins().iconst(self.ptr_ty, -1);
                self.builder.ins().jump(merge, &[neg1.into()]);

                self.builder.switch_to_block(merge);
                self.builder.seal_block(merge);
                self.builder.block_params(merge)[0]
            }
            Combinator::RepeatUntil { node, until } => {
                let loop_header = self.builder.create_block();
                self.builder.append_block_param(loop_header, self.ptr_ty);
                let done_block = self.builder.create_block();
                self.builder.append_block_param(done_block, self.ptr_ty);

                self.builder.ins().jump(loop_header, &[pos.into()]);

                self.builder.switch_to_block(loop_header);
                let cursor = self.builder.block_params(loop_header)[0];

                // Probe `until` without consuming input or recording failures.
                self.call_set_neg(1);
                let stop_res = self.compile_node(until, cursor, EmitMode::Silent);
                self.call_set_neg(-1);
                let zero = self.builder.ins().iconst(self.ptr_ty, 0);
                let stop = self
                    .builder
                    .ins()
                    .icmp(IntCC::SignedGreaterThanOrEqual, stop_res, zero);

                let step_block = self.builder.create_block();
                self.builder
                    .ins()
                    .brif(stop, done_block, &[cursor.into()], step_block, &[]);

                self.builder.switch_to_block(step_block);
                self.builder.seal_block(step_block);
                let saved_iter = match emit {
                    EmitMode::Dynamic(_) => Some(self.call_events_len()),
                    EmitMode::Silent => None,
                };
                let next = self.compile_node(node, cursor, emit);
                let advanced = self
                    .builder
                    .ins()
                    .icmp(IntCC::SignedGreaterThan, next, cursor);

                let break_block = self.builder.create_block();
                self.builder
                    .ins()
                    .brif(advanced, loop_header, &[next.into()], break_block, &[]);
                self.builder.seal_block(loop_header);

                self.builder.switch_to_block(break_block);
                self.builder.seal_block(break_block);
                if let Some(saved) = saved_iter {
                    self.call_events_truncate(saved);
                }
                self.builder.ins().jump(done_block, &[cursor.into()]);

                self.builder.switch_to_block(done_block);
                self.builder.seal_block(done_block);
                self.builder.block_params(done_block)[0]
            }
            Combinator::Recognize(inner) => {
                let end = self.compile_node(inner, pos, EmitMode::Silent);
                let zero = self.builder.ins().iconst(self.ptr_ty, 0);
                let ok = self
                    .builder
                    .ins()
                    .icmp(IntCC::SignedGreaterThanOrEqual, end, zero);

                let ok_block = self.builder.create_block();
                let merge = self.builder.create_block();
                self.builder.append_block_param(merge, self.ptr_ty);

                let neg1 = self.builder.ins().iconst(self.ptr_ty, -1);
                self.builder
                    .ins()
                    .brif(ok, ok_block, &[], merge, &[neg1.into()]);

                self.builder.switch_to_block(ok_block);
                self.builder.seal_block(ok_block);
                self.emit_token_if(emit, pos, end);
                self.builder.ins().jump(merge, &[end.into()]);

                self.builder.switch_to_block(merge);
                self.builder.seal_block(merge);
                self.builder.block_params(merge)[0]
            }
            Combinator::Label { node, label } => {
                let label_id = self.intern_label(label);
                let end = self.compile_node(node, pos, emit);
                let zero = self.builder.ins().iconst(self.ptr_ty, 0);
                let ok = self
                    .builder
                    .ins()
                    .icmp(IntCC::SignedGreaterThanOrEqual, end, zero);

                let fail_block = self.builder.create_block();
                let merge = self.builder.create_block();
                self.builder.append_block_param(merge, self.ptr_ty);

                self.builder
                    .ins()
                    .brif(ok, merge, &[end.into()], fail_block, &[]);

                self.builder.switch_to_block(fail_block);
                self.builder.seal_block(fail_block);
                self.call_record_label(pos, label_id);
                let neg1 = self.builder.ins().iconst(self.ptr_ty, -1);
                self.builder.ins().jump(merge, &[neg1.into()]);

                self.builder.switch_to_block(merge);
                self.builder.seal_block(merge);
                self.builder.block_params(merge)[0]
            }
        }
    }

    fn compile_zero_or_more(&mut self, inner: &Node<N>, start_pos: Value, emit: EmitMode) -> Value {
        let loop_header = self.builder.create_block();
        self.builder.append_block_param(loop_header, self.ptr_ty);
        let done_block = self.builder.create_block();
        self.builder.append_block_param(done_block, self.ptr_ty);

        self.builder.ins().jump(loop_header, &[start_pos.into()]);

        self.builder.switch_to_block(loop_header);
        let cursor = self.builder.block_params(loop_header)[0];

        let saved_events = match emit {
            EmitMode::Dynamic(_) => Some(self.call_events_len()),
            EmitMode::Silent => None,
        };
        let next = self.compile_node(inner, cursor, emit);
        let advanced = self
            .builder
            .ins()
            .icmp(IntCC::SignedGreaterThan, next, cursor);

        let break_block = self.builder.create_block();
        self.builder
            .ins()
            .brif(advanced, loop_header, &[next.into()], break_block, &[]);

        self.builder.seal_block(loop_header);

        self.builder.switch_to_block(break_block);
        self.builder.seal_block(break_block);
        if let Some(saved) = saved_events {
            self.call_events_truncate(saved);
        }
        self.builder.ins().jump(done_block, &[cursor.into()]);

        self.builder.switch_to_block(done_block);
        self.builder.seal_block(done_block);
        self.builder.block_params(done_block)[0]
    }

    fn compile_repeat(
        &mut self,
        inner: &Node<N>,
        min: usize,
        max: Option<usize>,
        start_pos: Value,
        emit: EmitMode,
    ) -> Value {
        let saved_outer = match emit {
            EmitMode::Dynamic(_) => Some(self.call_events_len()),
            EmitMode::Silent => None,
        };

        let fail_block = self.builder.create_block();
        let merge = self.builder.create_block();
        self.builder.append_block_param(merge, self.ptr_ty);

        // Required `min` iterations via a counted loop.
        let cursor_after_min = if min == 0 {
            start_pos
        } else {
            let min_header = self.builder.create_block();
            self.builder.append_block_param(min_header, self.ptr_ty); // cursor
            self.builder.append_block_param(min_header, self.ptr_ty); // count
            let min_done = self.builder.create_block();
            self.builder.append_block_param(min_done, self.ptr_ty);

            let zero = self.builder.ins().iconst(self.ptr_ty, 0);
            self.builder
                .ins()
                .jump(min_header, &[start_pos.into(), zero.into()]);

            self.builder.switch_to_block(min_header);
            let cur = self.builder.block_params(min_header)[0];
            let cnt = self.builder.block_params(min_header)[1];

            let next = self.compile_node(inner, cur, emit);
            let ok = self
                .builder
                .ins()
                .icmp(IntCC::SignedGreaterThanOrEqual, next, zero);
            let step_ok = self.builder.create_block();
            self.builder
                .ins()
                .brif(ok, step_ok, &[], fail_block, &[]);

            self.builder.switch_to_block(step_ok);
            self.builder.seal_block(step_ok);
            let one = self.builder.ins().iconst(self.ptr_ty, 1);
            let next_cnt = self.builder.ins().iadd(cnt, one);
            let min_val = self.builder.ins().iconst(self.ptr_ty, min as i64);
            let more = self
                .builder
                .ins()
                .icmp(IntCC::UnsignedLessThan, next_cnt, min_val);
            self.builder.ins().brif(
                more,
                min_header,
                &[next.into(), next_cnt.into()],
                min_done,
                &[next.into()],
            );
            self.builder.seal_block(min_header);

            self.builder.switch_to_block(min_done);
            self.builder.seal_block(min_done);
            self.builder.block_params(min_done)[0]
        };

        // Optional extra iterations up to `max`.
        let final_pos = match max {
            None => self.compile_zero_or_more(inner, cursor_after_min, emit),
            Some(m) if m <= min => cursor_after_min,
            Some(m) => {
                let extra_limit = m - min;
                let opt_header = self.builder.create_block();
                self.builder.append_block_param(opt_header, self.ptr_ty); // cursor
                self.builder.append_block_param(opt_header, self.ptr_ty); // count
                let opt_done = self.builder.create_block();
                self.builder.append_block_param(opt_done, self.ptr_ty);

                let zero = self.builder.ins().iconst(self.ptr_ty, 0);
                self.builder
                    .ins()
                    .jump(opt_header, &[cursor_after_min.into(), zero.into()]);

                self.builder.switch_to_block(opt_header);
                let cur = self.builder.block_params(opt_header)[0];
                let cnt = self.builder.block_params(opt_header)[1];

                let saved_iter = match emit {
                    EmitMode::Dynamic(_) => Some(self.call_events_len()),
                    EmitMode::Silent => None,
                };
                let next = self.compile_node(inner, cur, emit);
                let advanced = self
                    .builder
                    .ins()
                    .icmp(IntCC::SignedGreaterThan, next, cur);

                let iter_ok = self.builder.create_block();
                let iter_break = self.builder.create_block();
                self.builder
                    .ins()
                    .brif(advanced, iter_ok, &[], iter_break, &[]);

                self.builder.switch_to_block(iter_ok);
                self.builder.seal_block(iter_ok);
                let one = self.builder.ins().iconst(self.ptr_ty, 1);
                let next_cnt = self.builder.ins().iadd(cnt, one);
                let limit_val = self.builder.ins().iconst(self.ptr_ty, extra_limit as i64);
                let more = self
                    .builder
                    .ins()
                    .icmp(IntCC::UnsignedLessThan, next_cnt, limit_val);
                self.builder.ins().brif(
                    more,
                    opt_header,
                    &[next.into(), next_cnt.into()],
                    opt_done,
                    &[next.into()],
                );
                self.builder.seal_block(opt_header);

                self.builder.switch_to_block(iter_break);
                self.builder.seal_block(iter_break);
                if let Some(saved) = saved_iter {
                    self.call_events_truncate(saved);
                }
                self.builder.ins().jump(opt_done, &[cur.into()]);

                self.builder.switch_to_block(opt_done);
                self.builder.seal_block(opt_done);
                self.builder.block_params(opt_done)[0]
            }
        };

        self.builder.ins().jump(merge, &[final_pos.into()]);

        self.builder.switch_to_block(fail_block);
        self.builder.seal_block(fail_block);
        if let Some(saved) = saved_outer {
            self.call_events_truncate(saved);
        }
        let neg1 = self.builder.ins().iconst(self.ptr_ty, -1);
        self.builder.ins().jump(merge, &[neg1.into()]);

        self.builder.switch_to_block(merge);
        self.builder.seal_block(merge);
        self.builder.block_params(merge)[0]
    }

    fn load_input_ptr(&mut self) -> Value {
        self.builder.ins().load(
            self.ptr_ty,
            MachMemFlags::trusted(),
            self.ctx_val,
            offset_of!(JitContext, input_ptr) as i32,
        )
    }

    fn load_input_len(&mut self) -> Value {
        self.builder.ins().load(
            self.ptr_ty,
            MachMemFlags::trusted(),
            self.ctx_val,
            offset_of!(JitContext, input_len) as i32,
        )
    }

    fn compile_atom(&mut self, atom: &Atom, pos: Value) -> Value {
        match atom {
            Atom::RawBytes(pat) => match pat {
                BytePattern::Any => {
                    let len = self.load_input_len();
                    let in_bounds = self.builder.ins().icmp(IntCC::UnsignedLessThan, pos, len);
                    let one = self.builder.ins().iconst(self.ptr_ty, 1);
                    let next = self.builder.ins().iadd(pos, one);
                    let neg1 = self.builder.ins().iconst(self.ptr_ty, -1);
                    self.builder.ins().select(in_bounds, next, neg1)
                }
                BytePattern::Byte(b) => self.compile_single_byte_pred(pos, |builder, byte| {
                    let expected = builder.ins().iconst(types::I8, *b as i64);
                    builder.ins().icmp(IntCC::Equal, byte, expected)
                }),
                BytePattern::Range(range) => {
                    let start = *range.start();
                    let end = *range.end();
                    self.compile_single_byte_pred(pos, |builder, byte| {
                        let lo = builder.ins().iconst(types::I8, start as i64);
                        let hi = builder.ins().iconst(types::I8, end as i64);
                        let ge = builder
                            .ins()
                            .icmp(IntCC::UnsignedGreaterThanOrEqual, byte, lo);
                        let le = builder.ins().icmp(IntCC::UnsignedLessThanOrEqual, byte, hi);
                        builder.ins().band(ge, le)
                    })
                }
                BytePattern::OneOf(bytes) => {
                    if bytes.is_empty() {
                        return self.builder.ins().iconst(self.ptr_ty, -1);
                    }
                    self.compile_single_byte_pred(pos, |builder, byte| {
                        let mut acc = builder.ins().iconst(types::I8, 0);
                        for &b in bytes {
                            let expected = builder.ins().iconst(types::I8, b as i64);
                            let eq = builder.ins().icmp(IntCC::Equal, byte, expected);
                            acc = builder.ins().bor(acc, eq);
                        }
                        acc
                    })
                }
                BytePattern::Bytes(bytes) => self.compile_byte_slice_match(pos, bytes),
                BytePattern::Class(class) => self.compile_byte_class_match(pos, class),
                BytePattern::Take(count) => {
                    if *count == 0 {
                        return pos;
                    }
                    let len = self.load_input_len();
                    let remaining = self.builder.ins().isub(len, pos);
                    let need = self.builder.ins().iconst(self.ptr_ty, *count as i64);
                    let ok = self
                        .builder
                        .ins()
                        .icmp(IntCC::UnsignedGreaterThanOrEqual, remaining, need);
                    let next = self.builder.ins().iadd(pos, need);
                    let neg1 = self.builder.ins().iconst(self.ptr_ty, -1);
                    self.builder.ins().select(ok, next, neg1)
                }
                BytePattern::Run { class, min, max } => {
                    let table = class.to_table();
                    self.compile_byte_table_run(pos, &table, *min, *max)
                }
            },
            Atom::Unicode(pat) => match pat {
                UnicodePattern::Str(s) => self.compile_byte_slice_match(pos, s.as_bytes()),
                UnicodePattern::Char(c) if c.is_ascii() => {
                    let b = *c as u8;
                    self.compile_single_byte_pred(pos, |builder, byte| {
                        let expected = builder.ins().iconst(types::I8, b as i64);
                        builder.ins().icmp(IntCC::Equal, byte, expected)
                    })
                }
                UnicodePattern::Any => {
                    let len = self.load_input_len();
                    let in_bounds = self.builder.ins().icmp(IntCC::UnsignedLessThan, pos, len);
                    let check_block = self.builder.create_block();
                    let slow_block = self.builder.create_block();
                    let merge = self.builder.create_block();
                    self.builder.append_block_param(merge, self.ptr_ty);

                    let neg1 = self.builder.ins().iconst(self.ptr_ty, -1);
                    self.builder
                        .ins()
                        .brif(in_bounds, check_block, &[], merge, &[neg1.into()]);

                    self.builder.switch_to_block(check_block);
                    self.builder.seal_block(check_block);
                    let base = self.load_input_ptr();
                    let addr = self.builder.ins().iadd(base, pos);
                    let byte = self
                        .builder
                        .ins()
                        .load(types::I8, MachMemFlags::trusted(), addr, 0);
                    let ascii_limit = self.builder.ins().iconst(types::I8, 0x80);
                    let is_ascii =
                        self.builder
                            .ins()
                            .icmp(IntCC::UnsignedLessThan, byte, ascii_limit);
                    let next_ascii = self.builder.ins().iadd_imm_s(pos, 1);
                    self.builder.ins().brif(
                        is_ascii,
                        merge,
                        &[next_ascii.into()],
                        slow_block,
                        &[],
                    );

                    self.builder.switch_to_block(slow_block);
                    self.builder.seal_block(slow_block);
                    let slot = self.builder.create_sized_stack_slot(StackSlotData::new(
                        StackSlotKind::ExplicitSlot,
                        4,
                        2,
                    ));
                    let out_ptr = self.builder.ins().stack_addr(self.ptr_ty, slot, 0);
                    let fref = self.func_ref(self.runtime.decode_utf8);
                    let call = self
                        .builder
                        .ins()
                        .call(fref, &[self.ctx_val, pos, out_ptr]);
                    let slow_res = self.builder.inst_results(call)[0];
                    self.builder.ins().jump(merge, &[slow_res.into()]);

                    self.builder.switch_to_block(merge);
                    self.builder.seal_block(merge);
                    self.builder.block_params(merge)[0]
                }
                UnicodePattern::Char(c) => {
                    let expected = *c as u32;
                    self.compile_unicode_char_pred(pos, |builder, ch| {
                        let exp = builder.ins().iconst(types::I32, expected as i64);
                        builder.ins().icmp(IntCC::Equal, ch, exp)
                    })
                }
                UnicodePattern::Range(range) => {
                    let start = *range.start() as u32;
                    let end = *range.end() as u32;
                    if end <= 0x7F {
                        // Fast path: pure ASCII range check inline without FFI.
                        self.compile_single_byte_pred(pos, |builder, byte| {
                            let lo = builder.ins().iconst(types::I8, start as i64);
                            let hi = builder.ins().iconst(types::I8, end as i64);
                            let ge = builder
                                .ins()
                                .icmp(IntCC::UnsignedGreaterThanOrEqual, byte, lo);
                            let le = builder.ins().icmp(IntCC::UnsignedLessThanOrEqual, byte, hi);
                            builder.ins().band(ge, le)
                        })
                    } else {
                        self.compile_unicode_char_pred(pos, |builder, ch| {
                            let lo = builder.ins().iconst(types::I32, start as i64);
                            let hi = builder.ins().iconst(types::I32, end as i64);
                            let ge = builder
                                .ins()
                                .icmp(IntCC::UnsignedGreaterThanOrEqual, ch, lo);
                            let le = builder.ins().icmp(IntCC::UnsignedLessThanOrEqual, ch, hi);
                            builder.ins().band(ge, le)
                        })
                    }
                }
                UnicodePattern::OneOf(chars) => {
                    if chars.is_empty() {
                        return self.builder.ins().iconst(self.ptr_ty, -1);
                    }
                    if chars.iter().all(|c| c.is_ascii()) {
                        self.compile_single_byte_pred(pos, |builder, byte| {
                            let mut acc = builder.ins().iconst(types::I8, 0);
                            for &c in chars {
                                let expected = builder.ins().iconst(types::I8, c as u8 as i64);
                                let eq = builder.ins().icmp(IntCC::Equal, byte, expected);
                                acc = builder.ins().bor(acc, eq);
                            }
                            acc
                        })
                    } else {
                        self.compile_unicode_char_pred(pos, |builder, ch| {
                            let mut acc = builder.ins().iconst(types::I8, 0);
                            for &c in chars {
                                let expected = builder.ins().iconst(types::I32, c as u32 as i64);
                                let eq = builder.ins().icmp(IntCC::Equal, ch, expected);
                                acc = builder.ins().bor(acc, eq);
                            }
                            acc
                        })
                    }
                }
                UnicodePattern::Class(class) => {
                    if class.is_ascii_only() {
                        let table = unicode_ascii_table(class);
                        self.compile_byte_table_match(pos, &table)
                    } else {
                        self.compile_unicode_char_pred(pos, |builder, ch| {
                            emit_unicode_class_pred(builder, ch, class)
                        })
                    }
                }
                UnicodePattern::Run { class, min, max } => {
                    if class.is_ascii_only() {
                        let table = unicode_ascii_table(class);
                        self.compile_byte_table_run(pos, &table, *min, *max)
                    } else {
                        self.compile_unicode_class_run(pos, class, *min, *max)
                    }
                }
            },
        }
    }

    fn alloc_byte_table(&mut self, table: &[u8; 256]) -> i64 {
        let boxed: Box<[u8]> = table.to_vec().into_boxed_slice();
        let ptr = boxed.as_ptr() as usize as i64;
        self.literals.push(boxed);
        ptr
    }

    fn compile_byte_class_match(&mut self, pos: Value, class: &ByteClass) -> Value {
        let table = class.to_table();
        self.compile_byte_table_match(pos, &table)
    }

    fn compile_byte_table_match(&mut self, pos: Value, table: &[u8; 256]) -> Value {
        let tbl_ptr = self.alloc_byte_table(table);
        let ptr_ty = self.ptr_ty;
        self.compile_single_byte_pred(pos, |builder, byte| {
            let idx = builder.ins().uextend(ptr_ty, byte);
            let base = builder.ins().iconst(ptr_ty, tbl_ptr);
            let addr = builder.ins().iadd(base, idx);
            builder
                .ins()
                .load(types::I8, MachMemFlags::trusted(), addr, 0)
        })
    }

    fn compile_byte_table_run(
        &mut self,
        pos: Value,
        table: &[u8; 256],
        min: usize,
        max: Option<usize>,
    ) -> Value {
        let tbl_ptr = self.alloc_byte_table(table);
        let input_len = self.load_input_len();
        let remaining = self.builder.ins().isub(input_len, pos);

        let limit = match max {
            Some(m) => {
                let m_val = self.builder.ins().iconst(self.ptr_ty, m as i64);
                let rem_lt = self
                    .builder
                    .ins()
                    .icmp(IntCC::UnsignedLessThan, remaining, m_val);
                self.builder.ins().select(rem_lt, remaining, m_val)
            }
            None => remaining,
        };

        let input_ptr = self.load_input_ptr();
        let tbl_base = self.builder.ins().iconst(self.ptr_ty, tbl_ptr);

        let loop_header = self.builder.create_block();
        self.builder.append_block_param(loop_header, self.ptr_ty); // count
        let done_block = self.builder.create_block();
        self.builder.append_block_param(done_block, self.ptr_ty); // final_count

        let zero = self.builder.ins().iconst(self.ptr_ty, 0);
        self.builder.ins().jump(loop_header, &[zero.into()]);

        self.builder.switch_to_block(loop_header);
        let count = self.builder.block_params(loop_header)[0];

        let has_more = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, count, limit);
        let check_block = self.builder.create_block();
        self.builder
            .ins()
            .brif(has_more, check_block, &[], done_block, &[count.into()]);

        self.builder.switch_to_block(check_block);
        self.builder.seal_block(check_block);
        let cur_pos = self.builder.ins().iadd(pos, count);
        let byte_addr = self.builder.ins().iadd(input_ptr, cur_pos);
        let byte = self
            .builder
            .ins()
            .load(types::I8, MachMemFlags::trusted(), byte_addr, 0);
        let byte_idx = self.builder.ins().uextend(self.ptr_ty, byte);
        let tbl_addr = self.builder.ins().iadd(tbl_base, byte_idx);
        let matched = self
            .builder
            .ins()
            .load(types::I8, MachMemFlags::trusted(), tbl_addr, 0);

        let one = self.builder.ins().iconst(self.ptr_ty, 1);
        let next_count = self.builder.ins().iadd(count, one);
        self.builder.ins().brif(
            matched,
            loop_header,
            &[next_count.into()],
            done_block,
            &[count.into()],
        );
        self.builder.seal_block(loop_header);

        self.builder.switch_to_block(done_block);
        self.builder.seal_block(done_block);
        let final_count = self.builder.block_params(done_block)[0];
        let min_val = self.builder.ins().iconst(self.ptr_ty, min as i64);
        let enough = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, final_count, min_val);
        let end_pos = self.builder.ins().iadd(pos, final_count);
        let neg1 = self.builder.ins().iconst(self.ptr_ty, -1);
        self.builder.ins().select(enough, end_pos, neg1)
    }

    fn compile_unicode_class_run(
        &mut self,
        pos: Value,
        class: &UnicodeClass,
        min: usize,
        max: Option<usize>,
    ) -> Value {
        let slot = self.builder.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            4,
            2,
        ));
        let out_ptr = self.builder.ins().stack_addr(self.ptr_ty, slot, 0);
        let decode_fref = self.func_ref(self.runtime.decode_utf8);

        let loop_header = self.builder.create_block();
        self.builder.append_block_param(loop_header, self.ptr_ty); // cursor
        self.builder.append_block_param(loop_header, self.ptr_ty); // count
        let done_block = self.builder.create_block();
        self.builder.append_block_param(done_block, self.ptr_ty); // final_cursor
        self.builder.append_block_param(done_block, self.ptr_ty); // final_count

        let zero = self.builder.ins().iconst(self.ptr_ty, 0);
        self.builder
            .ins()
            .jump(loop_header, &[pos.into(), zero.into()]);

        self.builder.switch_to_block(loop_header);
        let cursor = self.builder.block_params(loop_header)[0];
        let count = self.builder.block_params(loop_header)[1];

        if let Some(m) = max {
            let m_val = self.builder.ins().iconst(self.ptr_ty, m as i64);
            let under_max = self
                .builder
                .ins()
                .icmp(IntCC::UnsignedLessThan, count, m_val);
            let decode_block = self.builder.create_block();
            self.builder.ins().brif(
                under_max,
                decode_block,
                &[],
                done_block,
                &[cursor.into(), count.into()],
            );
            self.builder.switch_to_block(decode_block);
            self.builder.seal_block(decode_block);
        }

        let call = self
            .builder
            .ins()
            .call(decode_fref, &[self.ctx_val, cursor, out_ptr]);
        let next_cursor = self.builder.inst_results(call)[0];
        let decoded = self
            .builder
            .ins()
            .icmp(IntCC::SignedGreaterThanOrEqual, next_cursor, zero);

        let check_block = self.builder.create_block();
        self.builder.ins().brif(
            decoded,
            check_block,
            &[],
            done_block,
            &[cursor.into(), count.into()],
        );

        self.builder.switch_to_block(check_block);
        self.builder.seal_block(check_block);
        let ch = self
            .builder
            .ins()
            .load(types::I32, MachMemFlags::trusted(), out_ptr, 0);
        let matched = emit_unicode_class_pred(self.builder, ch, class);
        let one = self.builder.ins().iconst(self.ptr_ty, 1);
        let next_count = self.builder.ins().iadd(count, one);
        self.builder.ins().brif(
            matched,
            loop_header,
            &[next_cursor.into(), next_count.into()],
            done_block,
            &[cursor.into(), count.into()],
        );
        self.builder.seal_block(loop_header);

        self.builder.switch_to_block(done_block);
        self.builder.seal_block(done_block);
        let final_cursor = self.builder.block_params(done_block)[0];
        let final_count = self.builder.block_params(done_block)[1];
        let min_val = self.builder.ins().iconst(self.ptr_ty, min as i64);
        let enough = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, final_count, min_val);
        let neg1 = self.builder.ins().iconst(self.ptr_ty, -1);
        self.builder.ins().select(enough, final_cursor, neg1)
    }

    fn compile_byte_slice_match(&mut self, pos: Value, bytes: &[u8]) -> Value {
        if bytes.is_empty() {
            return pos;
        }
        if bytes.len() == 1 {
            let b = bytes[0];
            return self.compile_single_byte_pred(pos, |builder, byte| {
                let expected = builder.ins().iconst(types::I8, b as i64);
                builder.ins().icmp(IntCC::Equal, byte, expected)
            });
        }

        let boxed: Box<[u8]> = bytes.to_vec().into_boxed_slice();
        let pat_ptr = boxed.as_ptr() as usize as i64;
        let pat_len = boxed.len() as i64;
        self.literals.push(boxed);

        let fref = self.func_ref(self.runtime.match_bytes);
        let ptr_val = self.builder.ins().iconst(self.ptr_ty, pat_ptr);
        let len_val = self.builder.ins().iconst(self.ptr_ty, pat_len);
        let call = self
            .builder
            .ins()
            .call(fref, &[self.ctx_val, pos, ptr_val, len_val]);
        self.builder.inst_results(call)[0]
    }

    fn compile_single_byte_pred(
        &mut self,
        pos: Value,
        pred: impl FnOnce(&mut FunctionBuilder<'b>, Value) -> Value,
    ) -> Value {
        let len = self.load_input_len();
        let in_bounds = self.builder.ins().icmp(IntCC::UnsignedLessThan, pos, len);

        let check_block = self.builder.create_block();
        let merge = self.builder.create_block();
        self.builder.append_block_param(merge, self.ptr_ty);

        let neg1 = self.builder.ins().iconst(self.ptr_ty, -1);
        self.builder
            .ins()
            .brif(in_bounds, check_block, &[], merge, &[neg1.into()]);

        self.builder.switch_to_block(check_block);
        self.builder.seal_block(check_block);
        let base = self.load_input_ptr();
        let addr = self.builder.ins().iadd(base, pos);
        let byte = self
            .builder
            .ins()
            .load(types::I8, MachMemFlags::trusted(), addr, 0);
        let matched = pred(self.builder, byte);
        let one = self.builder.ins().iconst(self.ptr_ty, 1);
        let next = self.builder.ins().iadd(pos, one);
        let res = self.builder.ins().select(matched, next, neg1);
        self.builder.ins().jump(merge, &[res.into()]);

        self.builder.switch_to_block(merge);
        self.builder.seal_block(merge);
        self.builder.block_params(merge)[0]
    }

    fn compile_unicode_char_pred(
        &mut self,
        pos: Value,
        pred: impl FnOnce(&mut FunctionBuilder<'b>, Value) -> Value,
    ) -> Value {
        let len = self.load_input_len();
        let in_bounds = self.builder.ins().icmp(IntCC::UnsignedLessThan, pos, len);

        let load_block = self.builder.create_block();
        let slow_block = self.builder.create_block();
        let check_block = self.builder.create_block();
        self.builder.append_block_param(check_block, self.ptr_ty); // next
        self.builder.append_block_param(check_block, types::I32); // ch
        let merge = self.builder.create_block();
        self.builder.append_block_param(merge, self.ptr_ty);

        let neg1 = self.builder.ins().iconst(self.ptr_ty, -1);
        self.builder
            .ins()
            .brif(in_bounds, load_block, &[], merge, &[neg1.into()]);

        // Fast path: single-byte ASCII without FFI.
        self.builder.switch_to_block(load_block);
        self.builder.seal_block(load_block);
        let base = self.load_input_ptr();
        let addr = self.builder.ins().iadd(base, pos);
        let byte = self
            .builder
            .ins()
            .load(types::I8, MachMemFlags::trusted(), addr, 0);
        let ascii_limit = self.builder.ins().iconst(types::I8, 0x80);
        let is_ascii = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, byte, ascii_limit);
        let ascii_ch = self.builder.ins().uextend(types::I32, byte);
        let next_ascii = self.builder.ins().iadd_imm_s(pos, 1);
        self.builder.ins().brif(
            is_ascii,
            check_block,
            &[next_ascii.into(), ascii_ch.into()],
            slow_block,
            &[],
        );

        // Slow path: multi-byte UTF-8 via FFI.
        self.builder.switch_to_block(slow_block);
        self.builder.seal_block(slow_block);
        let slot = self.builder.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            4,
            2,
        ));
        let out_ptr = self.builder.ins().stack_addr(self.ptr_ty, slot, 0);
        let fref = self.func_ref(self.runtime.decode_utf8);
        let call = self
            .builder
            .ins()
            .call(fref, &[self.ctx_val, pos, out_ptr]);
        let next_slow = self.builder.inst_results(call)[0];
        let zero = self.builder.ins().iconst(self.ptr_ty, 0);
        let ok = self
            .builder
            .ins()
            .icmp(IntCC::SignedGreaterThanOrEqual, next_slow, zero);
        let load_slow_ch = self.builder.create_block();
        self.builder
            .ins()
            .brif(ok, load_slow_ch, &[], merge, &[neg1.into()]);

        self.builder.switch_to_block(load_slow_ch);
        self.builder.seal_block(load_slow_ch);
        let slow_ch = self
            .builder
            .ins()
            .load(types::I32, MachMemFlags::trusted(), out_ptr, 0);
        self.builder
            .ins()
            .jump(check_block, &[next_slow.into(), slow_ch.into()]);

        self.builder.switch_to_block(check_block);
        self.builder.seal_block(check_block);
        let next = self.builder.block_params(check_block)[0];
        let ch = self.builder.block_params(check_block)[1];
        let matched = pred(self.builder, ch);
        let res = self.builder.ins().select(matched, next, neg1);
        self.builder.ins().jump(merge, &[res.into()]);

        self.builder.switch_to_block(merge);
        self.builder.seal_block(merge);
        self.builder.block_params(merge)[0]
    }
}

fn unicode_ascii_table(class: &UnicodeClass) -> [u8; 256] {
    let mut table = [0u8; 256];
    for b in 0u8..=0x7F {
        if class.matches(b as char) {
            table[b as usize] = 1;
        }
    }
    table
}

fn emit_unicode_range_pred(
    builder: &mut FunctionBuilder<'_>,
    ch: Value,
    item: &UnicodeRange,
) -> Value {
    match item {
        UnicodeRange::Char(c) => {
            let expected = builder.ins().iconst(types::I32, *c as u32 as i64);
            builder.ins().icmp(IntCC::Equal, ch, expected)
        }
        UnicodeRange::Range(range) => {
            let lo = builder.ins().iconst(types::I32, *range.start() as u32 as i64);
            let hi = builder.ins().iconst(types::I32, *range.end() as u32 as i64);
            let ge = builder
                .ins()
                .icmp(IntCC::UnsignedGreaterThanOrEqual, ch, lo);
            let le = builder.ins().icmp(IntCC::UnsignedLessThanOrEqual, ch, hi);
            builder.ins().band(ge, le)
        }
    }
}

fn emit_unicode_class_pred(
    builder: &mut FunctionBuilder<'_>,
    ch: Value,
    class: &UnicodeClass,
) -> Value {
    let included = if class.include.is_empty() {
        builder.ins().iconst(types::I8, 1)
    } else {
        let mut acc = builder.ins().iconst(types::I8, 0);
        for item in &class.include {
            let m = emit_unicode_range_pred(builder, ch, item);
            acc = builder.ins().bor(acc, m);
        }
        acc
    };

    if class.exclude.is_empty() {
        included
    } else {
        let mut excluded = builder.ins().iconst(types::I8, 0);
        for item in &class.exclude {
            let m = emit_unicode_range_pred(builder, ch, item);
            excluded = builder.ins().bor(excluded, m);
        }
        let zero = builder.ins().iconst(types::I8, 0);
        let not_excluded = builder.ins().icmp(IntCC::Equal, excluded, zero);
        builder.ins().band(included, not_excluded)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interpreter::InterpreterCompiler;

    #[test]
    fn jit_matches_interpreter_on_mixed_bytes_and_unicode() {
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
            "emoji",
            Node::unicode(UnicodePattern::Char('🚀')),
        );
        set.add_rule(
            "packet",
            Node::sequence(vec![
                Node::rule_ref("magic").with_exported(false),
                Node::unicode(UnicodePattern::Char(':')).with_exported(false),
                Node::rule_ref("tag"),
                Node::optional(Node::rule_ref("emoji")),
                Node::eof().with_exported(false),
            ]),
        );

        let interp = set
            .clone()
            .compile_with(&InterpreterCompiler)
            .expect("valid grammar");
        let jit = set
            .compile_with(&JitCompiler::new().with_opt_level(OptLevel::Speed))
            .expect("JIT compiles");

        let mut input = vec![0x89, 0x50, b':'];
        input.extend_from_slice("abc🚀".as_bytes());

        let interp_events = interp
            .run(&input)
            .collect::<Result<Vec<_>, _>>()
            .expect("interpreter parse");
        let jit_events = jit
            .run(&input)
            .collect::<Result<Vec<_>, _>>()
            .expect("JIT parse");

        assert_eq!(jit_events, interp_events);
    }

    #[test]
    fn jit_reports_compile_and_parse_errors() {
        let mut no_entry: ParserSet<&str> = ParserSet::new();
        no_entry.add_rule("a", Node::unicode(UnicodePattern::Char('a')));
        assert!(matches!(
            no_entry.compile_with(&JitCompiler::new()),
            Err(JitError::NoEntry)
        ));

        let mut set = ParserSet::with_entry("word");
        set.add_rule(
            "word",
            Node::sequence(vec![
                Node::unicode(UnicodePattern::Str("hi".into())),
                Node::eof(),
            ]),
        );

        let jit = set
            .compile_with(&JitCompiler::new().with_opt_level(OptLevel::None))
            .expect("JIT compiles");
        let err = jit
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
