use std::fmt::{self, Display};
use std::hash::Hash;

use crate::output::{Event, Location, ProgramOutput, Span};

/// Errors returned when building a [`Tree`] from a [`ProgramOutput`] stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TreeError<N: Display + Hash, E> {
    /// The underlying [`ProgramOutput`] stream yielded an error.
    Output(E),
    /// An [`Event::Exit`] was encountered with no matching open [`Event::Enter`].
    UnexpectedExit { rule: N, span: Span },
    /// An [`Event::Exit`] did not match the most recently opened rule.
    MismatchedExit { expected: N, found: N, span: Span },
    /// The event stream ended while a rule was still open.
    UnclosedRule { rule: N, location: Location },
}

impl<N: Display + Hash, E: Display> Display for TreeError<N, E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TreeError::Output(err) => write!(f, "program output error: {err}"),
            TreeError::UnexpectedExit { rule, span } => {
                write!(f, "unexpected exit for rule '{rule}' at [{span}]")
            }
            TreeError::MismatchedExit {
                expected,
                found,
                span,
            } => write!(
                f,
                "mismatched exit at [{span}]: expected '{expected}', found '{found}'"
            ),
            TreeError::UnclosedRule { rule, location } => {
                write!(f, "unclosed rule '{rule}' entered at @{location}")
            }
        }
    }
}

impl<N: Display + Hash + fmt::Debug, E: std::error::Error + 'static> std::error::Error
    for TreeError<N, E>
{
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            TreeError::Output(err) => Some(err),
            _ => None,
        }
    }
}

/// A node in a parse [`Tree`] constructed from [`ProgramOutput`] events.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum TreeNode<N: Display + Hash> {
    /// A matched named rule with its byte span and child nodes.
    Rule {
        rule: N,
        span: Span,
        children: Vec<TreeNode<N>>,
    },
    /// A matched terminal/leaf token with its byte span.
    Token { span: Span },
}

impl<N: Display + Hash> TreeNode<N> {
    /// Returns the byte span covered by this node.
    pub fn span(&self) -> Span {
        match self {
            TreeNode::Rule { span, .. } | TreeNode::Token { span } => *span,
        }
    }

    /// Returns the rule name if this node is a [`TreeNode::Rule`].
    pub fn rule(&self) -> Option<&N> {
        match self {
            TreeNode::Rule { rule, .. } => Some(rule),
            TreeNode::Token { .. } => None,
        }
    }

    /// Returns the child nodes (empty slice for [`TreeNode::Token`]).
    pub fn children(&self) -> &[TreeNode<N>] {
        match self {
            TreeNode::Rule { children, .. } => children,
            TreeNode::Token { .. } => &[],
        }
    }

    /// Returns `true` if this node is a [`TreeNode::Rule`].
    pub fn is_rule(&self) -> bool {
        matches!(self, TreeNode::Rule { .. })
    }

    /// Returns `true` if this node is a [`TreeNode::Token`].
    pub fn is_token(&self) -> bool {
        matches!(self, TreeNode::Token { .. })
    }

    /// Slices `input` by this node's span, returning `None` if out of bounds.
    pub fn slice_bytes<'a>(&self, input: &'a [u8]) -> Option<&'a [u8]> {
        self.span().slice_bytes(input)
    }

    /// Slices `input` by this node's span, returning `None` if out of bounds or
    /// not on UTF-8 boundaries.
    pub fn slice_str<'a>(&self, input: &'a str) -> Option<&'a str> {
        self.span().slice_str(input)
    }

    fn fmt_indented(&self, f: &mut fmt::Formatter<'_>, depth: usize) -> fmt::Result {
        for _ in 0..depth {
            f.write_str("  ")?;
        }
        match self {
            TreeNode::Rule {
                rule,
                span,
                children,
            } => {
                writeln!(f, "{rule} [{span}]")?;
                for child in children {
                    child.fmt_indented(f, depth + 1)?;
                }
                Ok(())
            }
            TreeNode::Token { span } => writeln!(f, "token [{span}]"),
        }
    }
}

impl<N: Display + Hash> Display for TreeNode<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.fmt_indented(f, 0)
    }
}

/// A parse tree materialized from a [`ProgramOutput`] event stream.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Tree<N: Display + Hash> {
    roots: Vec<TreeNode<N>>,
}

impl<N: Display + Hash> Tree<N> {
    /// Returns all top-level nodes in the tree.
    pub fn roots(&self) -> &[TreeNode<N>] {
        &self.roots
    }

    /// Returns the single root node if the tree has exactly one top-level node.
    pub fn root(&self) -> Option<&TreeNode<N>> {
        if self.roots.len() == 1 {
            Some(&self.roots[0])
        } else {
            None
        }
    }

    /// Consumes the tree and returns its top-level nodes.
    pub fn into_roots(self) -> Vec<TreeNode<N>> {
        self.roots
    }

    /// Returns `true` if the tree contains no nodes.
    pub fn is_empty(&self) -> bool {
        self.roots.is_empty()
    }
}

impl<N: Display + Hash + Eq> Tree<N> {
    /// Consumes a [`ProgramOutput`] stream and materializes it into a [`Tree`].
    pub fn from_output<O: ProgramOutput<N>>(
        output: O,
    ) -> Result<Self, TreeError<N, O::Error>> {
        struct OpenRule<N: Display + Hash> {
            rule: N,
            location: Location,
            children: Vec<TreeNode<N>>,
        }

        let mut stack: Vec<OpenRule<N>> = Vec::new();
        let mut roots: Vec<TreeNode<N>> = Vec::new();

        for item in output {
            let event = item.map_err(TreeError::Output)?;
            match event {
                Event::Enter { rule, location } => {
                    stack.push(OpenRule {
                        rule,
                        location,
                        children: Vec::new(),
                    });
                }
                Event::Token { span } => {
                    let node = TreeNode::Token { span };
                    if let Some(parent) = stack.last_mut() {
                        parent.children.push(node);
                    } else {
                        roots.push(node);
                    }
                }
                Event::Exit { rule, span } => {
                    let Some(open) = stack.pop() else {
                        return Err(TreeError::UnexpectedExit { rule, span });
                    };
                    if open.rule != rule {
                        return Err(TreeError::MismatchedExit {
                            expected: open.rule,
                            found: rule,
                            span,
                        });
                    }
                    let node = TreeNode::Rule {
                        rule: open.rule,
                        span,
                        children: open.children,
                    };
                    if let Some(parent) = stack.last_mut() {
                        parent.children.push(node);
                    } else {
                        roots.push(node);
                    }
                }
            }
        }

        if let Some(open) = stack.pop() {
            return Err(TreeError::UnclosedRule {
                rule: open.rule,
                location: open.location,
            });
        }

        Ok(Self { roots })
    }
}

impl<N: Display + Hash> Display for Tree<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for root in &self.roots {
            root.fmt_indented(f, 0)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atom::UnicodePattern;
    use crate::combinator::Node;
    use crate::interpreter::InterpreterCompiler;
    use crate::parser_set::ParserSet;
    use crate::program::Program;
    use std::vec::IntoIter;

    struct VecOutput<N: Display + Hash> {
        events: IntoIter<Result<Event<N>, &'static str>>,
    }

    impl<N: Display + Hash> Iterator for VecOutput<N> {
        type Item = Result<Event<N>, &'static str>;

        fn next(&mut self) -> Option<Self::Item> {
            self.events.next()
        }
    }

    impl<N: Display + Hash> ProgramOutput<N> for VecOutput<N> {
        type Error = &'static str;
    }

    #[test]
    fn builds_nested_tree_from_interpreter_output() {
        let mut set = ParserSet::with_entry("pair");
        set.add_rule(
            "ident",
            Node::one_or_more(Node::unicode(UnicodePattern::Range('a'..='z'))),
        );
        set.add_rule(
            "pair",
            Node::sequence(vec![
                Node::rule_ref("ident"),
                Node::unicode(UnicodePattern::Char('=')).with_exported(false),
                Node::rule_ref("ident"),
                Node::eof().with_exported(false),
            ]),
        );

        let interp = set
            .compile_with(&InterpreterCompiler)
            .expect("valid grammar");
        let input = "ab=cd";
        let tree = interp.run(input.as_bytes()).into_tree().expect("valid tree");

        let root = tree.root().expect("single root");
        assert_eq!(root.rule(), Some(&"pair"));
        assert_eq!(root.span(), Span::new(0, 5));
        assert_eq!(root.slice_str(input), Some("ab=cd"));
        assert_eq!(root.children().len(), 2);

        let lhs = &root.children()[0];
        assert_eq!(lhs.rule(), Some(&"ident"));
        assert_eq!(lhs.slice_str(input), Some("ab"));
        assert_eq!(lhs.children().len(), 2);
        assert!(lhs.children()[0].is_token());
        assert_eq!(lhs.children()[0].slice_str(input), Some("a"));

        let rhs = &root.children()[1];
        assert_eq!(rhs.rule(), Some(&"ident"));
        assert_eq!(rhs.slice_str(input), Some("cd"));
    }

    #[test]
    fn detects_malformed_event_streams() {
        let unexpected_exit = VecOutput {
            events: vec![Ok(Event::Exit {
                rule: "a",
                span: Span::new(0, 1),
            })]
            .into_iter(),
        };
        assert_eq!(
            Tree::from_output(unexpected_exit),
            Err(TreeError::UnexpectedExit {
                rule: "a",
                span: Span::new(0, 1),
            })
        );

        let mismatched = VecOutput {
            events: vec![
                Ok(Event::Enter {
                    rule: "a",
                    location: 0,
                }),
                Ok(Event::Exit {
                    rule: "b",
                    span: Span::new(0, 1),
                }),
            ]
            .into_iter(),
        };
        assert_eq!(
            Tree::from_output(mismatched),
            Err(TreeError::MismatchedExit {
                expected: "a",
                found: "b",
                span: Span::new(0, 1),
            })
        );

        let unclosed = VecOutput {
            events: vec![Ok(Event::Enter {
                rule: "a",
                location: 0,
            })]
            .into_iter(),
        };
        assert_eq!(
            Tree::from_output(unclosed),
            Err(TreeError::UnclosedRule {
                rule: "a",
                location: 0,
            })
        );

        let stream_err = VecOutput::<&str> {
            events: vec![Err("boom")].into_iter(),
        };
        assert_eq!(Tree::from_output(stream_err), Err(TreeError::Output("boom")));
    }
}
