use std::fmt::Display;
use std::hash::Hash;

use crate::parser_set::ParserSet;
use crate::program::Program;

/// A backend compiler that lowers a [`ParserSet`] into an executable [`Program`].
pub trait Compiler<N: Display + Hash> {
    /// Executable program type produced by this compiler.
    type Program: Program<N>;

    /// Error returned when a [`ParserSet`] cannot be compiled.
    type Error;

    /// Compiles `parser` into an executable [`Self::Program`].
    fn compile(&self, parser: ParserSet<N>) -> Result<Self::Program, Self::Error>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atom::UnicodePattern;
    use crate::combinator::Node;
    use crate::output::{Event, ProgramOutput, Span};
    use crate::parser_set::ValidationError;
    use std::vec::IntoIter;

    struct MockOutput<N: Display + Hash> {
        events: IntoIter<Result<Event<N>, &'static str>>,
    }

    impl<N: Display + Hash> Iterator for MockOutput<N> {
        type Item = Result<Event<N>, &'static str>;

        fn next(&mut self) -> Option<Self::Item> {
            self.events.next()
        }
    }

    impl<N: Display + Hash> ProgramOutput<N> for MockOutput<N> {
        type Error = &'static str;
    }

    struct MockProgram<N: Display + Hash> {
        entry: Option<N>,
        rule_count: usize,
    }

    impl<N: Display + Hash + Clone> Program<N> for MockProgram<N> {
        type Output<'a>
            = MockOutput<N>
        where
            Self: 'a;

        fn run<'a>(&'a self, input: &'a [u8]) -> Self::Output<'a> {
            let events = match &self.entry {
                Some(rule) => vec![
                    Ok(Event::Enter {
                        rule: rule.clone(),
                        location: 0,
                    }),
                    Ok(Event::Exit {
                        rule: rule.clone(),
                        span: Span::new(0, input.len()),
                    }),
                ],
                None => vec![Err("no entry")],
            };
            MockOutput {
                events: events.into_iter(),
            }
        }
    }

    struct MockCompiler;

    impl<N: Display + Hash + Eq + Clone> Compiler<N> for MockCompiler {
        type Program = MockProgram<N>;
        type Error = Vec<ValidationError<N>>;

        fn compile(&self, parser: ParserSet<N>) -> Result<Self::Program, Self::Error> {
            parser.validate()?;
            Ok(MockProgram {
                rule_count: parser.len(),
                entry: parser.entry().cloned(),
            })
        }
    }

    #[test]
    fn compiler_trait_compiles_parser_set_and_propagates_errors() {
        let mut set = ParserSet::with_entry("tag");
        set.add_rule(
            "tag",
            Node::one_or_more(Node::unicode(UnicodePattern::Range('a'..='z'))),
        );

        let compiler = MockCompiler;
        let program = compiler.compile(set.clone()).expect("valid parser set");
        assert_eq!(program.entry, Some("tag"));
        assert_eq!(program.rule_count, 1);

        let via_helper = set.compile_with(&compiler).expect("valid parser set");
        assert_eq!(via_helper.entry, Some("tag"));

        let invalid: ParserSet<&str> = ParserSet::with_entry("missing");
        let errors = invalid.compile_with(&compiler).err().unwrap();
        assert_eq!(errors, vec![ValidationError::MissingEntry("missing")]);
    }
}
