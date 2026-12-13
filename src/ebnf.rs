use alloc::borrow::ToOwned;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt::{self, Display};
#[cfg(feature = "cranelift")]
use std::cell::OnceCell;
#[cfg(all(feature = "std", not(feature = "cranelift")))]
use std::sync::OnceLock;

use crate::atom::{Atom, ByteClass, BytePattern, UnicodeClass, UnicodePattern, UnicodeRange};
use crate::combinator::{Combinator, Node};
use crate::compiler::Compiler;
use crate::interpreter::ParseError;
use crate::output::{Event, Location, ProgramOutput, Span};
use crate::parser_set::ParserSet;
use crate::program::Program;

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

impl core::error::Error for EbnfError {}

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

impl<E: core::error::Error + 'static> core::error::Error for EbnfCompileError<E> {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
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
    parse_stream(input)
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
// Self-hosted EBNF grammar built on bunce's own combinators
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EbnfRule {
    Grammar,
    RuleDef,
    RuleDefAhead,
    SilentMark,
    ChoiceExpr,
    SeqExpr,
    DiffExpr,
    PrefixExpr,
    SilentPrefix,
    AndPrefix,
    NotPrefix,
    PostfixExpr,
    PostfixOp,
    OptOp,
    StarOp,
    PlusOp,
    RepeatBounds,
    RepeatMax,
    Uint,
    Primary,
    Group,
    DoubleString,
    SingleString,
    CharClass,
    NegateMark,
    ClassItem,
    ClassRange,
    ClassChar,
    RegexLit,
    RegexChoice,
    RegexSeq,
    RegexPostfix,
    RegexAtom,
    RegexGroup,
    RegexShorthand,
    RegexEscapedChar,
    RegexPlainChar,
    HexCharLit,
    AnyDot,
    EmptySym,
    Ident,
    EscapeSeq,
    Ws,
}

fn hex_byte_class() -> ByteClass {
    ByteClass::new()
        .range(b'0'..=b'9')
        .range(b'a'..=b'f')
        .range(b'A'..=b'F')
}

fn build_ebnf_parser_set() -> ParserSet<EbnfRule> {
    let mut set = ParserSet::with_entry(EbnfRule::Grammar);

    let ws_ref = || Node::rule_ref(EbnfRule::Ws).with_exported(false);
    let silent_ch = |c: char| Node::unicode(UnicodePattern::Char(c)).with_exported(false);
    let silent_str = |s: &str| Node::unicode(UnicodePattern::Str(s.into())).with_exported(false);
    let ch = |c: char| Node::unicode(UnicodePattern::Char(c));

    // Silent whitespace & comments: whitespace run, `//...\n`, `/*...*/`, `(*...*)`.
    let ws_bytes = ByteClass::new()
        .byte(b' ')
        .byte(b'\t')
        .byte(b'\r')
        .byte(b'\n');
    let line_comment = Node::sequence(vec![
        silent_str("//"),
        Node::utf8_string(UnicodeClass::new().not_char('\n'), 0, None).with_exported(false),
    ]);
    let c_block_comment = Node::sequence(vec![
        silent_str("/*"),
        Node::eventually(silent_str("*/")).with_exported(false),
    ]);
    let ebnf_block_comment = Node::sequence(vec![
        silent_str("(*"),
        Node::eventually(silent_str("*)")).with_exported(false),
    ]);
    set.add_rule(
        EbnfRule::Ws,
        Node::zero_or_more(Node::choice(vec![
            Node::byte_run(ws_bytes, 1, None),
            line_comment,
            c_block_comment,
            ebnf_block_comment,
        ]))
        .with_exported(false),
    );

    // Identifiers: [a-zA-Z_][a-zA-Z0-9_]* (inner tokens suppressed; Exit carries exact span).
    let ident_start = ByteClass::new()
        .range(b'a'..=b'z')
        .range(b'A'..=b'Z')
        .byte(b'_');
    let ident_cont = ByteClass::new()
        .range(b'a'..=b'z')
        .range(b'A'..=b'Z')
        .range(b'0'..=b'9')
        .byte(b'_');
    set.add_rule(
        EbnfRule::Ident,
        Node::sequence(vec![
            Node::recognize(Node::sequence(vec![
                Node::byte_class(ident_start),
                Node::byte_run(ident_cont, 0, None),
            ]))
            .with_exported(false),
        ]),
    );

    // Unsigned integer for repetition bounds (Exit carries exact span).
    set.add_rule(
        EbnfRule::Uint,
        Node::sequence(vec![
            Node::byte_run(ByteClass::new().range(b'0'..=b'9'), 1, None).with_exported(false),
        ]),
    );

    // Escape sequence helper (silent).
    let hex = hex_byte_class();
    set.add_rule(
        EbnfRule::EscapeSeq,
        Node::sequence(vec![
            ch('\\'),
            Node::choice(vec![
                Node::sequence(vec![ch('x'), Node::byte_run(hex.clone(), 2, Some(2))]),
                Node::sequence(vec![
                    ch('u'),
                    ch('{'),
                    Node::byte_run(hex.clone(), 1, None),
                    ch('}'),
                ]),
                Node::sequence(vec![ch('u'), Node::byte_run(hex.clone(), 4, Some(4))]),
                Node::sequence(vec![ch('U'), Node::byte_run(hex.clone(), 8, Some(8))]),
                Node::unicode(UnicodePattern::Any),
            ]),
        ])
        .with_exported(false),
    );

    // Grammar ::= Ws RuleDef* Ws EOF
    set.add_rule(
        EbnfRule::Grammar,
        Node::sequence(vec![
            ws_ref(),
            Node::zero_or_more(Node::rule_ref(EbnfRule::RuleDef)),
            ws_ref(),
            Node::label(Node::eof().with_exported(false), "end of grammar"),
        ]),
    );

    // RuleDefAhead (silent lookahead): [~ Ws] Ident Ws ("::=" | ":=")
    set.add_rule(
        EbnfRule::RuleDefAhead,
        Node::sequence(vec![
            Node::optional(Node::sequence(vec![silent_ch('~'), ws_ref()])),
            Node::rule_ref(EbnfRule::Ident).with_exported(false),
            ws_ref(),
            Node::choice(vec![silent_str("::="), silent_str(":=")]),
        ])
        .with_exported(false),
    );

    set.add_rule(EbnfRule::SilentMark, Node::sequence(vec![silent_ch('~')]));

    // RuleDef ::= (SilentMark Ws)? Ident Ws ("::=" | ":=") ChoiceExpr Ws ';'? Ws
    set.add_rule(
        EbnfRule::RuleDef,
        Node::sequence(vec![
            Node::optional(Node::sequence(vec![
                Node::rule_ref(EbnfRule::SilentMark),
                ws_ref(),
            ])),
            Node::rule_ref(EbnfRule::Ident),
            ws_ref(),
            Node::label(
                Node::choice(vec![silent_str("::="), silent_str(":=")]),
                "'::=' or ':='",
            ),
            Node::rule_ref(EbnfRule::ChoiceExpr),
            ws_ref(),
            Node::optional(silent_ch(';')),
            ws_ref(),
        ]),
    );

    // ChoiceExpr ::= SeqExpr (Ws '|' SeqExpr)*
    set.add_rule(
        EbnfRule::ChoiceExpr,
        Node::sequence(vec![
            Node::rule_ref(EbnfRule::SeqExpr),
            Node::zero_or_more(Node::sequence(vec![
                ws_ref(),
                silent_ch('|'),
                Node::rule_ref(EbnfRule::SeqExpr),
            ])),
        ]),
    );

    // SeqExpr ::= (Ws !RuleDefAhead DiffExpr)+
    set.add_rule(
        EbnfRule::SeqExpr,
        Node::one_or_more(Node::sequence(vec![
            ws_ref(),
            Node::not(Node::rule_ref(EbnfRule::RuleDefAhead)),
            Node::rule_ref(EbnfRule::DiffExpr),
        ])),
    );

    // DiffExpr ::= PrefixExpr (Ws '-' PrefixExpr)*
    set.add_rule(
        EbnfRule::DiffExpr,
        Node::sequence(vec![
            Node::rule_ref(EbnfRule::PrefixExpr),
            Node::zero_or_more(Node::sequence(vec![
                ws_ref(),
                silent_ch('-'),
                Node::rule_ref(EbnfRule::PrefixExpr),
            ])),
        ]),
    );

    // PrefixExpr ::= SilentPrefix | AndPrefix | NotPrefix | PostfixExpr
    set.add_rule(
        EbnfRule::SilentPrefix,
        Node::sequence(vec![
            ws_ref(),
            silent_ch('~'),
            Node::rule_ref(EbnfRule::PrefixExpr),
        ]),
    );
    set.add_rule(
        EbnfRule::AndPrefix,
        Node::sequence(vec![
            ws_ref(),
            silent_ch('&'),
            Node::rule_ref(EbnfRule::PrefixExpr),
        ]),
    );
    set.add_rule(
        EbnfRule::NotPrefix,
        Node::sequence(vec![
            ws_ref(),
            silent_ch('!'),
            Node::rule_ref(EbnfRule::PrefixExpr),
        ]),
    );
    set.add_rule(
        EbnfRule::PrefixExpr,
        Node::choice(vec![
            Node::rule_ref(EbnfRule::SilentPrefix),
            Node::rule_ref(EbnfRule::AndPrefix),
            Node::rule_ref(EbnfRule::NotPrefix),
            Node::rule_ref(EbnfRule::PostfixExpr),
        ]),
    );

    // PostfixExpr ::= Ws Primary PostfixOp*
    set.add_rule(EbnfRule::OptOp, Node::sequence(vec![silent_ch('?')]));
    set.add_rule(EbnfRule::StarOp, Node::sequence(vec![silent_ch('*')]));
    set.add_rule(EbnfRule::PlusOp, Node::sequence(vec![silent_ch('+')]));
    set.add_rule(
        EbnfRule::RepeatMax,
        Node::sequence(vec![
            silent_ch(','),
            ws_ref(),
            Node::optional(Node::rule_ref(EbnfRule::Uint)),
            ws_ref(),
        ]),
    );
    set.add_rule(
        EbnfRule::RepeatBounds,
        Node::sequence(vec![
            silent_ch('{'),
            ws_ref(),
            Node::rule_ref(EbnfRule::Uint),
            ws_ref(),
            Node::optional(Node::rule_ref(EbnfRule::RepeatMax)),
            Node::label(silent_ch('}'), "'}'"),
        ]),
    );
    set.add_rule(
        EbnfRule::PostfixOp,
        Node::choice(vec![
            Node::rule_ref(EbnfRule::OptOp),
            Node::rule_ref(EbnfRule::StarOp),
            Node::rule_ref(EbnfRule::PlusOp),
            Node::rule_ref(EbnfRule::RepeatBounds),
        ]),
    );
    set.add_rule(
        EbnfRule::PostfixExpr,
        Node::sequence(vec![
            ws_ref(),
            Node::rule_ref(EbnfRule::Primary),
            Node::zero_or_more(Node::rule_ref(EbnfRule::PostfixOp)),
        ]),
    );

    // Primary
    set.add_rule(
        EbnfRule::Group,
        Node::sequence(vec![
            silent_ch('('),
            Node::rule_ref(EbnfRule::ChoiceExpr),
            ws_ref(),
            Node::label(silent_ch(')'), "closing ')'"),
        ]),
    );
    set.add_rule(
        EbnfRule::DoubleString,
        Node::sequence(vec![
            silent_ch('"'),
            Node::recognize(Node::repeat_until(
                Node::choice(vec![
                    Node::rule_ref(EbnfRule::EscapeSeq),
                    Node::unicode(UnicodePattern::Any),
                ]),
                ch('"'),
            ))
            .with_exported(false),
            Node::label(silent_ch('"'), "closing '\"'"),
        ]),
    );
    set.add_rule(
        EbnfRule::SingleString,
        Node::sequence(vec![
            silent_ch('\''),
            Node::recognize(Node::repeat_until(
                Node::choice(vec![
                    Node::rule_ref(EbnfRule::EscapeSeq),
                    Node::unicode(UnicodePattern::Any),
                ]),
                ch('\''),
            ))
            .with_exported(false),
            Node::label(silent_ch('\''), "closing '\\''"),
        ]),
    );

    // Character classes: '[' '^'? ClassItem+ ']'
    set.add_rule(EbnfRule::NegateMark, Node::sequence(vec![silent_ch('^')]));
    let double_bs_unicode = Node::sequence(vec![
        silent_str("\\\\u{"),
        Node::byte_run(hex.clone(), 1, None),
        ch('}'),
    ]);
    set.add_rule(
        EbnfRule::ClassChar,
        Node::sequence(vec![
            Node::recognize(Node::choice(vec![
                double_bs_unicode,
                Node::rule_ref(EbnfRule::EscapeSeq),
                Node::utf8_class(UnicodeClass::new().not_char(']')),
            ]))
            .with_exported(false),
        ]),
    );
    set.add_rule(
        EbnfRule::ClassRange,
        Node::sequence(vec![
            Node::rule_ref(EbnfRule::ClassChar),
            silent_ch('-'),
            Node::not(ch(']')),
            Node::rule_ref(EbnfRule::ClassChar),
        ]),
    );
    set.add_rule(
        EbnfRule::ClassItem,
        Node::choice(vec![
            Node::rule_ref(EbnfRule::ClassRange),
            Node::rule_ref(EbnfRule::ClassChar),
        ]),
    );
    set.add_rule(
        EbnfRule::CharClass,
        Node::sequence(vec![
            silent_ch('['),
            Node::optional(Node::rule_ref(EbnfRule::NegateMark)),
            Node::one_or_more(Node::rule_ref(EbnfRule::ClassItem)),
            Node::label(silent_ch(']'), "closing ']'"),
        ]),
    );

    // Regex literals: '/' RegexChoice '/'
    set.add_rule(
        EbnfRule::RegexGroup,
        Node::sequence(vec![
            silent_ch('('),
            Node::rule_ref(EbnfRule::RegexChoice),
            Node::label(silent_ch(')'), "closing ')'"),
        ]),
    );
    set.add_rule(
        EbnfRule::RegexShorthand,
        Node::sequence(vec![
            Node::recognize(Node::sequence(vec![
                ch('\\'),
                Node::unicode(UnicodePattern::OneOf(vec!['d', 's', 'w'])),
            ]))
            .with_exported(false),
        ]),
    );
    set.add_rule(
        EbnfRule::RegexEscapedChar,
        Node::sequence(vec![
            Node::recognize(Node::rule_ref(EbnfRule::EscapeSeq)).with_exported(false),
        ]),
    );
    let regex_plain = UnicodeClass::new()
        .not_char('/')
        .not_char('|')
        .not_char(')')
        .not_char('[')
        .not_char('(')
        .not_char('.')
        .not_char('\\');
    set.add_rule(
        EbnfRule::RegexPlainChar,
        Node::sequence(vec![Node::utf8_class(regex_plain).with_exported(false)]),
    );
    set.add_rule(
        EbnfRule::RegexAtom,
        Node::choice(vec![
            Node::rule_ref(EbnfRule::RegexGroup),
            Node::rule_ref(EbnfRule::CharClass),
            Node::rule_ref(EbnfRule::AnyDot),
            Node::rule_ref(EbnfRule::RegexShorthand),
            Node::rule_ref(EbnfRule::RegexEscapedChar),
            Node::rule_ref(EbnfRule::RegexPlainChar),
        ]),
    );
    set.add_rule(
        EbnfRule::RegexPostfix,
        Node::sequence(vec![
            Node::rule_ref(EbnfRule::RegexAtom),
            Node::zero_or_more(Node::rule_ref(EbnfRule::PostfixOp)),
        ]),
    );
    set.add_rule(
        EbnfRule::RegexSeq,
        Node::zero_or_more(Node::rule_ref(EbnfRule::RegexPostfix)),
    );
    set.add_rule(
        EbnfRule::RegexChoice,
        Node::sequence(vec![
            Node::rule_ref(EbnfRule::RegexSeq),
            Node::zero_or_more(Node::sequence(vec![
                silent_ch('|'),
                Node::rule_ref(EbnfRule::RegexSeq),
            ])),
        ]),
    );
    set.add_rule(
        EbnfRule::RegexLit,
        Node::sequence(vec![
            silent_ch('/'),
            Node::rule_ref(EbnfRule::RegexChoice),
            Node::label(silent_ch('/'), "closing '/'"),
        ]),
    );

    // Hex char literal: '#' ('x' | 'X') [0-9a-fA-F]+
    set.add_rule(
        EbnfRule::HexCharLit,
        Node::sequence(vec![
            silent_ch('#'),
            Node::raw_bytes(BytePattern::OneOf(vec![b'x', b'X'])).with_exported(false),
            Node::byte_run(hex, 1, None).with_exported(false),
        ]),
    );

    set.add_rule(EbnfRule::AnyDot, Node::sequence(vec![silent_ch('.')]));
    set.add_rule(EbnfRule::EmptySym, Node::sequence(vec![silent_ch('ε')]));

    set.add_rule(
        EbnfRule::Primary,
        Node::choice(vec![
            Node::rule_ref(EbnfRule::Group),
            Node::rule_ref(EbnfRule::DoubleString),
            Node::rule_ref(EbnfRule::SingleString),
            Node::rule_ref(EbnfRule::CharClass),
            Node::rule_ref(EbnfRule::RegexLit),
            Node::rule_ref(EbnfRule::HexCharLit),
            Node::rule_ref(EbnfRule::AnyDot),
            Node::rule_ref(EbnfRule::EmptySym),
            Node::rule_ref(EbnfRule::Ident),
        ]),
    );

    set
}

#[cfg(feature = "cranelift")]
fn parse_stream(input: &str) -> Result<ParserSet<String>, EbnfError> {
    thread_local! {
        static PROG: OnceCell<crate::jit::JitProgram<EbnfRule>> = const { OnceCell::new() };
    }
    PROG.with(|cell| {
        let prog = cell.get_or_init(|| {
            build_ebnf_parser_set()
                .compile_with(
                    &crate::jit::JitCompiler::new().with_opt_level(crate::jit::OptLevel::None),
                )
                .expect("built-in EBNF grammar must JIT-compile")
        });
        lower_event_stream(input, prog.run(input.as_bytes()))
    })
}

#[cfg(all(feature = "std", not(feature = "cranelift")))]
fn parse_stream(input: &str) -> Result<ParserSet<String>, EbnfError> {
    static PROG: OnceLock<crate::interpreter::Interpreter<EbnfRule>> = OnceLock::new();
    let prog = PROG.get_or_init(|| {
        build_ebnf_parser_set()
            .compile_with(&crate::interpreter::InterpreterCompiler)
            .expect("built-in EBNF grammar must compile")
    });
    lower_event_stream(input, prog.run(input.as_bytes()))
}

#[cfg(not(feature = "std"))]
fn parse_stream(input: &str) -> Result<ParserSet<String>, EbnfError> {
    let prog = build_ebnf_parser_set()
        .compile_with(&crate::interpreter::InterpreterCompiler)
        .expect("built-in EBNF grammar must compile");
    lower_event_stream(input, prog.run(input.as_bytes()))
}

// ---------------------------------------------------------------------------
// Direct streaming lowering: ProgramOutput<EbnfRule> -> ParserSet<String>
// ---------------------------------------------------------------------------

enum BuildFrame {
    RuleDef {
        silent: bool,
        name: Option<String>,
        expr: Option<Node<String>>,
    },
    Choice(Vec<Node<String>>),
    Seq(Vec<Node<String>>),
    Diff(Vec<Node<String>>),
    SilentPrefix(Option<Node<String>>),
    AndPrefix(Option<Node<String>>),
    NotPrefix(Option<Node<String>>),
    Postfix(Option<Node<String>>),
    RepeatBounds {
        min: Option<usize>,
        has_comma: bool,
        max: Option<usize>,
    },
    CharClass {
        negated: bool,
        items: Vec<UnicodeRange>,
    },
    ClassRange {
        first: Option<char>,
    },
    RegexSeq(Vec<Node<String>>),
}

struct StreamLowerer<'a> {
    src: &'a str,
    set: ParserSet<String>,
    first_rule: Option<String>,
    stack: Vec<BuildFrame>,
}

impl<'a> StreamLowerer<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            set: ParserSet::new(),
            first_rule: None,
            stack: Vec::with_capacity(16),
        }
    }

    #[inline]
    fn deliver_node(&mut self, node: Node<String>) {
        match self.stack.last_mut() {
            Some(BuildFrame::RuleDef { expr, .. }) => *expr = Some(node),
            Some(BuildFrame::Choice(v))
            | Some(BuildFrame::Seq(v))
            | Some(BuildFrame::Diff(v))
            | Some(BuildFrame::RegexSeq(v)) => v.push(node),
            Some(BuildFrame::SilentPrefix(slot))
            | Some(BuildFrame::AndPrefix(slot))
            | Some(BuildFrame::NotPrefix(slot))
            | Some(BuildFrame::Postfix(slot)) => *slot = Some(node),
            _ => {}
        }
    }

    #[inline]
    fn on_enter(&mut self, rule: EbnfRule) {
        match rule {
            EbnfRule::RuleDef => self.stack.push(BuildFrame::RuleDef {
                silent: false,
                name: None,
                expr: None,
            }),
            EbnfRule::ChoiceExpr | EbnfRule::RegexChoice => {
                self.stack.push(BuildFrame::Choice(Vec::new()));
            }
            EbnfRule::SeqExpr => self.stack.push(BuildFrame::Seq(Vec::new())),
            EbnfRule::RegexSeq => self.stack.push(BuildFrame::RegexSeq(Vec::new())),
            EbnfRule::DiffExpr => self.stack.push(BuildFrame::Diff(Vec::new())),
            EbnfRule::SilentPrefix => self.stack.push(BuildFrame::SilentPrefix(None)),
            EbnfRule::AndPrefix => self.stack.push(BuildFrame::AndPrefix(None)),
            EbnfRule::NotPrefix => self.stack.push(BuildFrame::NotPrefix(None)),
            EbnfRule::PostfixExpr | EbnfRule::RegexPostfix => {
                self.stack.push(BuildFrame::Postfix(None));
            }
            EbnfRule::RepeatBounds => self.stack.push(BuildFrame::RepeatBounds {
                min: None,
                has_comma: false,
                max: None,
            }),
            EbnfRule::RepeatMax => {
                if let Some(BuildFrame::RepeatBounds { has_comma, .. }) = self.stack.last_mut() {
                    *has_comma = true;
                }
            }
            EbnfRule::CharClass => self.stack.push(BuildFrame::CharClass {
                negated: false,
                items: Vec::new(),
            }),
            EbnfRule::ClassRange => self.stack.push(BuildFrame::ClassRange { first: None }),
            _ => {}
        }
    }

    #[inline]
    fn on_exit(&mut self, rule: EbnfRule, span: Span) -> Result<(), EbnfError> {
        match rule {
            EbnfRule::RuleDef => {
                if let Some(BuildFrame::RuleDef { silent, name, expr }) = self.stack.pop() {
                    let name = name.ok_or_else(|| error_at(self.src, span.start, "missing rule name"))?;
                    let mut expr = expr.ok_or_else(|| error_at(self.src, span.start, "missing rule body"))?;
                    if silent {
                        expr = expr.with_exported(false);
                    }
                    if self.first_rule.is_none() {
                        self.first_rule = Some(name.clone());
                    }
                    self.set.add_rule(name, expr);
                }
            }
            EbnfRule::SilentMark => {
                if let Some(BuildFrame::RuleDef { silent, .. }) = self.stack.last_mut() {
                    *silent = true;
                }
            }
            EbnfRule::ChoiceExpr | EbnfRule::RegexChoice => {
                if let Some(BuildFrame::Choice(mut branches)) = self.stack.pop() {
                    let node = if branches.len() == 1 {
                        branches.pop().unwrap()
                    } else {
                        Node::choice(branches)
                    };
                    self.deliver_node(node);
                }
            }
            EbnfRule::SeqExpr => {
                if let Some(BuildFrame::Seq(mut items)) = self.stack.pop() {
                    let node = if items.len() == 1 {
                        items.pop().unwrap()
                    } else {
                        Node::sequence(items)
                    };
                    self.deliver_node(node);
                }
            }
            EbnfRule::RegexSeq => {
                if let Some(BuildFrame::RegexSeq(mut items)) = self.stack.pop() {
                    let node = match items.len() {
                        0 => Node::empty(),
                        1 => items.pop().unwrap(),
                        _ => Node::sequence(items),
                    };
                    self.deliver_node(node);
                }
            }
            EbnfRule::DiffExpr => {
                if let Some(BuildFrame::Diff(mut items)) = self.stack.pop() {
                    let node = if items.len() == 1 {
                        items.pop().unwrap()
                    } else {
                        let base = items.remove(0);
                        fuse_difference(base, items)
                    };
                    self.deliver_node(node);
                }
            }
            EbnfRule::SilentPrefix => {
                if let Some(BuildFrame::SilentPrefix(Some(inner))) = self.stack.pop() {
                    self.deliver_node(inner.with_exported(false));
                }
            }
            EbnfRule::AndPrefix => {
                if let Some(BuildFrame::AndPrefix(Some(inner))) = self.stack.pop() {
                    self.deliver_node(Node::and(inner));
                }
            }
            EbnfRule::NotPrefix => {
                if let Some(BuildFrame::NotPrefix(Some(inner))) = self.stack.pop() {
                    self.deliver_node(Node::not(inner));
                }
            }
            EbnfRule::PostfixExpr | EbnfRule::RegexPostfix => {
                if let Some(BuildFrame::Postfix(Some(node))) = self.stack.pop() {
                    self.deliver_node(node);
                }
            }
            EbnfRule::OptOp => {
                if let Some(BuildFrame::Postfix(slot)) = self.stack.last_mut()
                    && let Some(node) = slot.take()
                {
                    *slot = Some(Node::optional(node));
                }
            }
            EbnfRule::StarOp => {
                if let Some(BuildFrame::Postfix(slot)) = self.stack.last_mut()
                    && let Some(node) = slot.take()
                {
                    *slot = Some(repeat_or_fuse_run(node, 0, None));
                }
            }
            EbnfRule::PlusOp => {
                if let Some(BuildFrame::Postfix(slot)) = self.stack.last_mut()
                    && let Some(node) = slot.take()
                {
                    *slot = Some(repeat_or_fuse_run(node, 1, None));
                }
            }
            EbnfRule::RepeatBounds => {
                if let Some(BuildFrame::RepeatBounds {
                    min: Some(min),
                    has_comma,
                    max,
                }) = self.stack.pop()
                {
                    let resolved_max = if has_comma { max } else { Some(min) };
                    if let Some(BuildFrame::Postfix(slot)) = self.stack.last_mut()
                        && let Some(node) = slot.take()
                    {
                        *slot = Some(repeat_or_fuse_run(node, min, resolved_max));
                    }
                }
            }
            EbnfRule::Uint => {
                let s = &self.src[span.start..span.end];
                let val = s.parse::<usize>().map_err(|_| {
                    error_at(self.src, span.start, "integer overflow in repetition bound")
                })?;
                if let Some(BuildFrame::RepeatBounds {
                    min,
                    has_comma,
                    max,
                }) = self.stack.last_mut()
                {
                    if *has_comma {
                        *max = Some(val);
                    } else {
                        *min = Some(val);
                    }
                }
            }
            EbnfRule::DoubleString | EbnfRule::SingleString => {
                let raw = &self.src[span.start + 1..span.end - 1];
                let unescaped = unescape_string(self.src, span.start + 1, raw)?;
                let mut chars = unescaped.chars();
                let node = match (chars.next(), chars.next()) {
                    (None, _) => Node::empty(),
                    (Some(c), None) => Node::unicode(UnicodePattern::Char(c)),
                    _ => Node::unicode(UnicodePattern::Str(unescaped)),
                };
                self.deliver_node(node);
            }
            EbnfRule::NegateMark => {
                if let Some(BuildFrame::CharClass { negated, .. }) = self.stack.last_mut() {
                    *negated = true;
                }
            }
            EbnfRule::ClassChar => {
                let raw = &self.src[span.start..span.end];
                let ch = decode_class_char(self.src, span.start, raw)?;
                match self.stack.last_mut() {
                    Some(BuildFrame::ClassRange { first }) => {
                        if let Some(start_ch) = first.take() {
                            if start_ch > ch {
                                return Err(error_at(
                                    self.src,
                                    span.start,
                                    format!("empty character range '{start_ch}'..='{ch}'"),
                                ));
                            }
                            self.stack.pop();
                            if let Some(BuildFrame::CharClass { items, .. }) = self.stack.last_mut()
                            {
                                items.push(UnicodeRange::Range(start_ch..=ch));
                            }
                            // Push dummy frame so `ClassRange` exit pops cleanly.
                            self.stack.push(BuildFrame::ClassRange { first: None });
                        } else {
                            *first = Some(ch);
                        }
                    }
                    Some(BuildFrame::CharClass { items, .. }) => {
                        items.push(UnicodeRange::Char(ch));
                    }
                    _ => {}
                }
            }
            EbnfRule::ClassRange => {
                self.stack.pop();
            }
            EbnfRule::CharClass => {
                if let Some(BuildFrame::CharClass { negated, mut items }) = self.stack.pop() {
                    let node = if negated {
                        Node::utf8_class(UnicodeClass {
                            include: Vec::new(),
                            exclude: items,
                        })
                    } else if items.len() == 1 {
                        match items.pop().unwrap() {
                            UnicodeRange::Char(c) => Node::unicode(UnicodePattern::Char(c)),
                            UnicodeRange::Range(r) => {
                                if *r.start() == '\u{0}' && *r.end() == '\u{10FFFF}' {
                                    Node::unicode(UnicodePattern::Any)
                                } else {
                                    Node::unicode(UnicodePattern::Range(r))
                                }
                            }
                        }
                    } else {
                        Node::utf8_class(UnicodeClass {
                            include: items,
                            exclude: Vec::new(),
                        })
                    };
                    self.deliver_node(node);
                }
            }
            EbnfRule::RegexShorthand => {
                let s = &self.src[span.start..span.end];
                let node = match s {
                    "\\d" => Node::unicode(UnicodePattern::Range('0'..='9')),
                    "\\s" => Node::unicode(UnicodePattern::OneOf(vec![' ', '\t', '\r', '\n'])),
                    "\\w" => Node::utf8_class(
                        UnicodeClass::new()
                            .range('a'..='z')
                            .range('A'..='Z')
                            .range('0'..='9')
                            .char('_'),
                    ),
                    _ => return Err(error_at(self.src, span.start, "unknown regex shorthand")),
                };
                self.deliver_node(node);
            }
            EbnfRule::RegexEscapedChar => {
                let raw = &self.src[span.start + 1..span.end];
                let ch = unescape_single(self.src, span.start, raw)?;
                self.deliver_node(Node::unicode(UnicodePattern::Char(ch)));
            }
            EbnfRule::RegexPlainChar => {
                let ch = self.src[span.start..span.end]
                    .chars()
                    .next()
                    .ok_or_else(|| error_at(self.src, span.start, "invalid regex char"))?;
                self.deliver_node(Node::unicode(UnicodePattern::Char(ch)));
            }
            EbnfRule::HexCharLit => {
                let hex = &self.src[span.start + 2..span.end];
                let ch = parse_hex_scalar(hex).ok_or_else(|| {
                    error_at(
                        self.src,
                        span.start,
                        "invalid Unicode scalar value in '#x' literal",
                    )
                })?;
                self.deliver_node(Node::unicode(UnicodePattern::Char(ch)));
            }
            EbnfRule::AnyDot => self.deliver_node(Node::unicode(UnicodePattern::Any)),
            EbnfRule::EmptySym => self.deliver_node(Node::empty()),
            EbnfRule::Ident => {
                let ident = &self.src[span.start..span.end];
                if let Some(BuildFrame::RuleDef { name, .. }) = self.stack.last_mut()
                    && name.is_none()
                {
                    *name = Some(ident.to_owned());
                } else {
                    let node = match ident {
                        "EOF" => Node::eof(),
                        "EMPTY" => Node::empty(),
                        _ => Node::rule_ref(ident.to_owned()),
                    };
                    self.deliver_node(node);
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn finish(mut self) -> ParserSet<String> {
        if let Some(entry) = self.first_rule {
            self.set.set_entry(entry);
        }
        self.set
    }
}

fn lower_event_stream<O: ProgramOutput<EbnfRule, Error = ParseError>>(
    src: &str,
    output: O,
) -> Result<ParserSet<String>, EbnfError> {
    let mut lowerer = StreamLowerer::new(src);
    for item in output {
        let event = item.map_err(|parse_err| {
            let msg = if parse_err.expected.is_empty() {
                "syntax error".to_owned()
            } else {
                format!("expected {}", parse_err.expected.join(", "))
            };
            error_at(src, parse_err.location, msg)
        })?;
        match event {
            Event::Enter { rule, .. } => lowerer.on_enter(rule),
            Event::Exit { rule, span } => lowerer.on_exit(rule, span)?,
            Event::Token { .. } => {}
        }
    }
    Ok(lowerer.finish())
}

fn fuse_difference(base: Node<String>, raw_exclusions: Vec<Node<String>>) -> Node<String> {
    if let Some(mut base_class) = node_into_unicode_class(&base) {
        let mut all_fusable = true;
        let mut exclude_items = Vec::new();
        for excl in &raw_exclusions {
            if let Some(excl_class) = node_into_unicode_class(excl)
                && excl_class.exclude.is_empty()
                && !excl_class.include.is_empty()
            {
                exclude_items.extend(excl_class.include);
            } else {
                all_fusable = false;
                break;
            }
        }
        if all_fusable {
            base_class.exclude.extend(exclude_items);
            return Node::utf8_class(base_class).with_exported(base.exported);
        }
    }

    let mut seq: Vec<Node<String>> = raw_exclusions.into_iter().map(Node::not).collect();
    seq.push(base);
    Node::sequence(seq)
}

fn decode_class_char(src: &str, offset: usize, raw: &str) -> Result<char, EbnfError> {
    if let Some(rest) = raw.strip_prefix("\\\\u{")
        && let Some(hex) = rest.strip_suffix('}')
    {
        return parse_hex_scalar(hex)
            .ok_or_else(|| error_at(src, offset, "invalid Unicode scalar value"));
    }
    if let Some(esc) = raw.strip_prefix('\\') {
        return unescape_single(src, offset, esc);
    }
    raw.chars()
        .next()
        .ok_or_else(|| error_at(src, offset, "empty class character"))
}

fn error_at(src: &str, offset: usize, message: impl Into<String>) -> EbnfError {
    let clamped = offset.min(src.len());
    let prefix = &src[..clamped];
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
        location: clamped,
        line,
        column: col,
    }
}

fn unescape_string(src: &str, base_offset: usize, raw: &str) -> Result<String, EbnfError> {
    if !raw.as_bytes().contains(&b'\\') {
        return Ok(raw.to_owned());
    }
    let mut out = String::with_capacity(raw.len());
    let mut bytes_pos = 0;
    let bytes = raw.as_bytes();
    while bytes_pos < bytes.len() {
        if bytes[bytes_pos] == b'\\' {
            let esc_start = base_offset + bytes_pos;
            bytes_pos += 1;
            let rest = &raw[bytes_pos..];
            let (ch, consumed) = unescape_prefix(src, esc_start, rest)?;
            out.push(ch);
            bytes_pos += consumed;
        } else {
            let ch = raw[bytes_pos..].chars().next().unwrap();
            out.push(ch);
            bytes_pos += ch.len_utf8();
        }
    }
    Ok(out)
}

fn unescape_single(src: &str, offset: usize, esc: &str) -> Result<char, EbnfError> {
    let (ch, _) = unescape_prefix(src, offset, esc)?;
    Ok(ch)
}

fn unescape_prefix(src: &str, offset: usize, rest: &str) -> Result<(char, usize), EbnfError> {
    let mut chars = rest.chars();
    let Some(first) = chars.next() else {
        return Err(error_at(src, offset, "unexpected end of escape sequence"));
    };
    match first {
        'n' => Ok(('\n', 1)),
        'r' => Ok(('\r', 1)),
        't' => Ok(('\t', 1)),
        '0' => Ok(('\0', 1)),
        '\\' => Ok(('\\', 1)),
        '"' => Ok(('"', 1)),
        '\'' => Ok(('\'', 1)),
        '/' => Ok(('/', 1)),
        '[' => Ok(('[', 1)),
        ']' => Ok((']', 1)),
        '-' => Ok(('-', 1)),
        '^' => Ok(('^', 1)),
        'x' => {
            let hex = rest.get(1..3).ok_or_else(|| {
                error_at(src, offset, "expected 2 hex digits in escape sequence")
            })?;
            let ch = parse_hex_scalar(hex)
                .ok_or_else(|| error_at(src, offset, "invalid Unicode scalar value in escape"))?;
            Ok((ch, 3))
        }
        'u' => {
            if let Some(after_brace) = rest.strip_prefix("u{") {
                let end = after_brace
                    .find('}')
                    .ok_or_else(|| error_at(src, offset, "invalid '\\u{...}' Unicode escape"))?;
                let hex = &after_brace[..end];
                let ch = parse_hex_scalar(hex)
                    .ok_or_else(|| error_at(src, offset, "invalid Unicode scalar value"))?;
                Ok((ch, 2 + end + 1))
            } else {
                let hex = rest.get(1..5).ok_or_else(|| {
                    error_at(src, offset, "expected 4 hex digits in escape sequence")
                })?;
                let ch = parse_hex_scalar(hex).ok_or_else(|| {
                    error_at(src, offset, "invalid Unicode scalar value in escape")
                })?;
                Ok((ch, 5))
            }
        }
        'U' => {
            let hex = rest.get(1..9).ok_or_else(|| {
                error_at(src, offset, "expected 8 hex digits in escape sequence")
            })?;
            let ch = parse_hex_scalar(hex)
                .ok_or_else(|| error_at(src, offset, "invalid Unicode scalar value in escape"))?;
            Ok((ch, 9))
        }
        other => Err(error_at(src, offset, format!("unknown escape '\\{other}'"))),
    }
}

fn node_into_unicode_class(node: &Node<String>) -> Option<UnicodeClass> {
    match &node.kind {
        Combinator::Atom(Atom::Unicode(UnicodePattern::Any)) => Some(UnicodeClass::new()),
        Combinator::Atom(Atom::Unicode(UnicodePattern::Char(c))) => {
            Some(UnicodeClass::new().char(*c))
        }
        Combinator::Atom(Atom::Unicode(UnicodePattern::Range(r))) => {
            Some(UnicodeClass::new().range(r.clone()))
        }
        Combinator::Atom(Atom::Unicode(UnicodePattern::OneOf(chars))) => {
            let mut class = UnicodeClass::new();
            for &c in chars {
                class = class.char(c);
            }
            Some(class)
        }
        Combinator::Atom(Atom::Unicode(UnicodePattern::Class(class))) => Some(class.clone()),
        _ => None,
    }
}

fn repeat_or_fuse_run(node: Node<String>, min: usize, max: Option<usize>) -> Node<String> {
    if let Some(class) = node_into_unicode_class(&node) {
        return Node::utf8_string(class, min, max).with_exported(node.exported);
    }
    match (min, max) {
        (0, None) => Node::zero_or_more(node),
        (1, None) => Node::one_or_more(node),
        _ => Node::repeat(node, min, max),
    }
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
        assert_eq!(err.column, 18);
        assert!(err.message.contains("closing ')'"));
    }

    #[test]
    fn parses_full_fluent_ebnf_and_runs_on_fluent_example() {
        let fluent_ebnf = include_str!("../tests/fluent.ebnf");
        let input = include_str!("../tests/fluent_example.ftl");

        let interp = compile(fluent_ebnf, &InterpreterCompiler).expect("Fluent EBNF compiles");
        let tree = interp
            .run(input.as_bytes())
            .into_tree()
            .expect("Fluent example parses cleanly");

        let root = tree.root().expect("single Resource root");
        assert_eq!(root.rule().map(String::as_str), Some("Resource"));

        let entries: Vec<_> = root
            .children()
            .iter()
            .filter(|child| child.rule().map(String::as_str) == Some("Entry"))
            .collect();
        assert_eq!(entries.len(), 4);
        assert_eq!(
            entries[1].children()[0].children()[0].slice_str(input),
            Some("hello-user")
        );
        assert_eq!(
            entries[3].children()[0].children()[0].slice_str(input),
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
