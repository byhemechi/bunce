use std::fmt::Display;
use std::hash::Hash;

use crate::output::ProgramOutput;

/// An executable backend program that runs over a byte slice to produce a stream
/// of [`Event`](crate::Event)s.
///
/// Programs are constructed from a [`ParserSet`](crate::ParserSet) via a
/// [`Compiler`](crate::Compiler).
pub trait Program<N: Display + Hash> {
    /// Stream of span and enter/exit events returned by [`Program::run`].
    type Output<'a>: ProgramOutput<N>
    where
        Self: 'a;

    /// Runs this program against `input`, returning a [`ProgramOutput`] iterator
    /// of span and rule enter/exit events.
    fn run<'a>(&'a self, input: &'a [u8]) -> Self::Output<'a>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output::{Event, Span};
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
        entry: N,
    }

    impl<N: Display + Hash + Clone> Program<N> for MockProgram<N> {
        type Output<'a>
            = MockOutput<N>
        where
            Self: 'a;

        fn run<'a>(&'a self, input: &'a [u8]) -> Self::Output<'a> {
            let events = if input.is_empty() {
                vec![Err("empty input")]
            } else {
                vec![
                    Ok(Event::Enter {
                        rule: self.entry.clone(),
                        location: 0,
                    }),
                    Ok(Event::Token {
                        span: Span::new(0, input.len()),
                    }),
                    Ok(Event::Exit {
                        rule: self.entry.clone(),
                        span: Span::new(0, input.len()),
                    }),
                ]
            };
            MockOutput {
                events: events.into_iter(),
            }
        }
    }

    #[test]
    fn program_trait_runs_on_input_and_yields_output_events() {
        let program = MockProgram { entry: "tag" };
        let events: Vec<_> = program
            .run(b"hello")
            .collect::<Result<Vec<_>, _>>()
            .expect("valid parse");

        assert_eq!(
            events,
            vec![
                Event::Enter {
                    rule: "tag",
                    location: 0,
                },
                Event::Token {
                    span: Span::new(0, 5),
                },
                Event::Exit {
                    rule: "tag",
                    span: Span::new(0, 5),
                },
            ]
        );

        let err = program
            .run(b"")
            .collect::<Result<Vec<_>, _>>()
            .unwrap_err();
        assert_eq!(err, "empty input");
    }
}
