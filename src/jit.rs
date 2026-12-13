use std::collections::HashMap;
use std::fmt::{self, Display};
use std::hash::Hash;
use std::mem::offset_of;
use std::vec::IntoIter;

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

/// Iterator of span and enter/exit [`Event`]s produced by [`JitProgram::run`].
#[derive(Debug)]
pub struct JitOutput<N: Display + Hash> {
    events: IntoIter<Result<Event<N>, ParseError>>,
}

impl<N: Display + Hash> Iterator for JitOutput<N> {
    type Item = Result<Event<N>, ParseError>;

    fn next(&mut self) -> Option<Self::Item> {
        self.events.next()
    }
}

impl<N: Display + Hash> ProgramOutput<N> for JitOutput<N> {
    type Error = ParseError;
}

type EntryFn = unsafe extern "C" fn(*mut JitContext, usize, u8) -> isize;

/// A Cranelift JIT-compiled backend implementing [`Program`].
pub struct JitProgram<N: Display + Hash> {
    _module: JITModule,
    _literals: Vec<Box<[u8]>>,
    rules: Vec<N>,
    labels: Vec<String>,
    entry_fn: EntryFn,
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
        = JitOutput<N>
    where
        Self: 'a;

    fn run<'a>(&'a self, input: &'a [u8]) -> Self::Output<'a> {
        let mut raw_events: Vec<RawEvent> = Vec::new();
        let mut expected_ids: Vec<usize> = Vec::new();
        let mut ctx = JitContext {
            input_ptr: input.as_ptr(),
            input_len: input.len(),
            events_ptr: &mut raw_events,
            furthest_error: 0,
            expected_ptr: &mut expected_ids,
            in_negative_lookahead: 0,
        };

        // SAFETY: `entry_fn` was finalized by `self._module` and stays valid for
        // the lifetime of `self`. `ctx` points to valid stack/slice data for the
        // duration of the call.
        let res = unsafe { (self.entry_fn)(&mut ctx, 0, 1) };

        let items = if res >= 0 {
            raw_events
                .into_iter()
                .map(|raw| {
                    Ok(match raw {
                        RawEvent::Enter { rule_id, location } => Event::Enter {
                            rule: self.rules[rule_id].clone(),
                            location,
                        },
                        RawEvent::Exit {
                            rule_id,
                            start,
                            end,
                        } => Event::Exit {
                            rule: self.rules[rule_id].clone(),
                            span: Span::new(start, end),
                        },
                        RawEvent::Token { start, end } => Event::Token {
                            span: Span::new(start, end),
                        },
                    })
                })
                .collect()
        } else {
            let expected = expected_ids
                .into_iter()
                .map(|id| self.labels[id].clone())
                .collect();
            vec![Err(ParseError {
                location: ctx.furthest_error,
                expected,
            })]
        };

        JitOutput {
            events: items.into_iter(),
        }
    }
}

// ---------------------------------------------------------------------------
// Runtime ABI shared between Rust and JIT-compiled code
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
enum RawEvent {
    Enter {
        rule_id: usize,
        location: Location,
    },
    Exit {
        rule_id: usize,
        start: Location,
        end: Location,
    },
    Token {
        start: Location,
        end: Location,
    },
}

#[repr(C)]
struct JitContext {
    input_ptr: *const u8,
    input_len: usize,
    events_ptr: *mut Vec<RawEvent>,
    furthest_error: usize,
    expected_ptr: *mut Vec<usize>,
    in_negative_lookahead: usize,
}

unsafe extern "C" fn bunce_events_len(ctx: *mut JitContext) -> usize {
    unsafe { (*(*ctx).events_ptr).len() }
}

unsafe extern "C" fn bunce_events_truncate(ctx: *mut JitContext, len: usize) {
    unsafe {
        (*(*ctx).events_ptr).truncate(len);
    }
}

unsafe extern "C" fn bunce_emit_enter(ctx: *mut JitContext, rule_id: usize, location: usize) {
    unsafe {
        (*(*ctx).events_ptr).push(RawEvent::Enter { rule_id, location });
    }
}

unsafe extern "C" fn bunce_emit_exit(
    ctx: *mut JitContext,
    rule_id: usize,
    start: usize,
    end: usize,
) {
    unsafe {
        (*(*ctx).events_ptr).push(RawEvent::Exit {
            rule_id,
            start,
            end,
        });
    }
}

unsafe extern "C" fn bunce_emit_token(ctx: *mut JitContext, start: usize, end: usize) {
    unsafe {
        (*(*ctx).events_ptr).push(RawEvent::Token { start, end });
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

unsafe extern "C" fn bunce_set_neg(ctx: *mut JitContext, delta: isize) {
    unsafe {
        let c = &mut *ctx;
        c.in_negative_lookahead = c.in_negative_lookahead.wrapping_add_signed(delta);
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
    events_len: FuncId,
    events_truncate: FuncId,
    emit_enter: FuncId,
    emit_exit: FuncId,
    emit_token: FuncId,
    record_failure: FuncId,
    record_label: FuncId,
    set_neg: FuncId,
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
    jit_builder.symbol("bunce_events_len", bunce_events_len as *const u8);
    jit_builder.symbol("bunce_events_truncate", bunce_events_truncate as *const u8);
    jit_builder.symbol("bunce_emit_enter", bunce_emit_enter as *const u8);
    jit_builder.symbol("bunce_emit_exit", bunce_emit_exit as *const u8);
    jit_builder.symbol("bunce_emit_token", bunce_emit_token as *const u8);
    jit_builder.symbol("bunce_record_failure", bunce_record_failure as *const u8);
    jit_builder.symbol("bunce_record_label", bunce_record_label as *const u8);
    jit_builder.symbol("bunce_set_neg", bunce_set_neg as *const u8);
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

    module
        .finalize_definitions()
        .map_err(|e| JitError::Cranelift(e.to_string()))?;

    let entry_idx = rule_ids[entry];
    let entry_ptr = module.get_finalized_function(rule_funcs[entry_idx]);
    // SAFETY: `entry_ptr` was compiled with `rule_sig` (`EntryFn`).
    let entry_fn: EntryFn = unsafe { std::mem::transmute(entry_ptr) };

    Ok(JitProgram {
        _module: module,
        _literals: literals,
        rules,
        labels,
        entry_fn,
    })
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
        events_len: decl("bunce_events_len", &[ptr_ty], Some(ptr_ty))?,
        events_truncate: decl("bunce_events_truncate", &[ptr_ty, ptr_ty], None)?,
        emit_enter: decl("bunce_emit_enter", &[ptr_ty, ptr_ty, ptr_ty], None)?,
        emit_exit: decl("bunce_emit_exit", &[ptr_ty, ptr_ty, ptr_ty, ptr_ty], None)?,
        emit_token: decl("bunce_emit_token", &[ptr_ty, ptr_ty, ptr_ty], None)?,
        record_failure: decl("bunce_record_failure", &[ptr_ty, ptr_ty], None)?,
        record_label: decl("bunce_record_label", &[ptr_ty, ptr_ty, ptr_ty], None)?,
        set_neg: decl("bunce_set_neg", &[ptr_ty, ptr_ty], None)?,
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
        let fref = self.func_ref(self.runtime.events_len);
        let call = self.builder.ins().call(fref, &[self.ctx_val]);
        self.builder.inst_results(call)[0]
    }

    fn call_events_truncate(&mut self, len: Value) {
        let fref = self.func_ref(self.runtime.events_truncate);
        self.builder.ins().call(fref, &[self.ctx_val, len]);
    }

    fn call_record_failure(&mut self, pos: Value) {
        let fref = self.func_ref(self.runtime.record_failure);
        self.builder.ins().call(fref, &[self.ctx_val, pos]);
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
        let fref = self.func_ref(self.runtime.set_neg);
        let d = self.builder.ins().iconst(self.ptr_ty, delta);
        self.builder.ins().call(fref, &[self.ctx_val, d]);
    }

    fn emit_enter_if(&mut self, emit: EmitMode, rule_id: usize, pos: Value) {
        let EmitMode::Dynamic(emit_val) = emit else {
            return;
        };
        let do_emit = self.builder.create_block();
        let cont = self.builder.create_block();
        self.builder.ins().brif(emit_val, do_emit, &[], cont, &[]);

        self.builder.switch_to_block(do_emit);
        self.builder.seal_block(do_emit);
        let fref = self.func_ref(self.runtime.emit_enter);
        let rid = self.builder.ins().iconst(self.ptr_ty, rule_id as i64);
        self.builder.ins().call(fref, &[self.ctx_val, rid, pos]);
        self.builder.ins().jump(cont, &[]);

        self.builder.switch_to_block(cont);
        self.builder.seal_block(cont);
    }

    fn emit_exit_if(&mut self, emit: EmitMode, rule_id: usize, start: Value, end: Value) {
        let EmitMode::Dynamic(emit_val) = emit else {
            return;
        };
        let do_emit = self.builder.create_block();
        let cont = self.builder.create_block();
        self.builder.ins().brif(emit_val, do_emit, &[], cont, &[]);

        self.builder.switch_to_block(do_emit);
        self.builder.seal_block(do_emit);
        let fref = self.func_ref(self.runtime.emit_exit);
        let rid = self.builder.ins().iconst(self.ptr_ty, rule_id as i64);
        self.builder
            .ins()
            .call(fref, &[self.ctx_val, rid, start, end]);
        self.builder.ins().jump(cont, &[]);

        self.builder.switch_to_block(cont);
        self.builder.seal_block(cont);
    }

    fn emit_token_if(&mut self, emit: EmitMode, start: Value, end: Value) {
        let EmitMode::Dynamic(emit_val) = emit else {
            return;
        };
        let do_emit = self.builder.create_block();
        let cont = self.builder.create_block();
        self.builder.ins().brif(emit_val, do_emit, &[], cont, &[]);

        self.builder.switch_to_block(do_emit);
        self.builder.seal_block(do_emit);
        let fref = self.func_ref(self.runtime.emit_token);
        self.builder
            .ins()
            .call(fref, &[self.ctx_val, start, end]);
        self.builder.ins().jump(cont, &[]);

        self.builder.switch_to_block(cont);
        self.builder.seal_block(cont);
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
                    self.builder.inst_results(call)[0]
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
        let next = self.builder.inst_results(call)[0];

        let zero = self.builder.ins().iconst(self.ptr_ty, 0);
        let ok = self
            .builder
            .ins()
            .icmp(IntCC::SignedGreaterThanOrEqual, next, zero);

        let check_block = self.builder.create_block();
        let merge = self.builder.create_block();
        self.builder.append_block_param(merge, self.ptr_ty);

        let neg1 = self.builder.ins().iconst(self.ptr_ty, -1);
        self.builder
            .ins()
            .brif(ok, check_block, &[], merge, &[neg1.into()]);

        self.builder.switch_to_block(check_block);
        self.builder.seal_block(check_block);
        let ch = self
            .builder
            .ins()
            .load(types::I32, MachMemFlags::trusted(), out_ptr, 0);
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
