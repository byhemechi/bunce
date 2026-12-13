#[path = "../tests/common/fluent.rs"]
mod fluent;

use std::fs;
use std::hint::black_box;
use std::path::Path;

#[cfg(feature = "cranelift")]
use bunce::{JitCompiler, OptLevel};
use bunce::{Compiler, InterpreterCompiler, Program, ProgramOutput};
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use fluent::build_fluent_parser_set;

const RESOURCE_FILES: &[&str] = &["simple.ftl", "menubar.ftl", "preferences.ftl"];
const CONTEXT_DIRS: &[&str] = &["browser", "preferences"];

fn load_resources() -> Vec<(&'static str, Vec<u8>)> {
    RESOURCE_FILES
        .iter()
        .map(|&name| {
            let path = Path::new("benches/fluent").join(name);
            let bytes = fs::read(&path)
                .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
            (name, bytes)
        })
        .collect()
}

fn load_contexts() -> Vec<(&'static str, Vec<Vec<u8>>)> {
    CONTEXT_DIRS
        .iter()
        .map(|&ctx_name| {
            let dir = Path::new("benches/fluent/contexts").join(ctx_name);
            let mut entries: Vec<_> = fs::read_dir(&dir)
                .unwrap_or_else(|e| panic!("failed to read {}: {e}", dir.display()))
                .map(|res| res.expect("dir entry").path())
                .filter(|p| p.extension().is_some_and(|ext| ext == "ftl"))
                .collect();
            entries.sort();

            let files = entries
                .into_iter()
                .map(|path| {
                    fs::read(&path)
                        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
                })
                .collect();
            (ctx_name, files)
        })
        .collect()
}

fn bench_parse_resource(c: &mut Criterion) {
    let resources = load_resources();
    let interp = InterpreterCompiler
        .compile(build_fluent_parser_set())
        .expect("Fluent grammar should compile for interpreter");

    #[cfg(feature = "cranelift")]
    let jit = JitCompiler::new()
        .compile(build_fluent_parser_set())
        .expect("Fluent grammar should JIT-compile");

    let mut events_group = c.benchmark_group("parse_resource");
    for (name, bytes) in &resources {
        events_group.throughput(Throughput::Bytes(bytes.len() as u64));

        events_group.bench_with_input(
            BenchmarkId::new("interpreter", name),
            bytes.as_slice(),
            |b, data| {
                b.iter(|| {
                    let count = interp.run(black_box(data)).count();
                    black_box(count)
                });
            },
        );

        #[cfg(feature = "cranelift")]
        events_group.bench_with_input(
            BenchmarkId::new("cranelift_jit", name),
            bytes.as_slice(),
            |b, data| {
                b.iter(|| {
                    let count = jit.run(black_box(data)).count();
                    black_box(count)
                });
            },
        );
    }
    events_group.finish();

    let mut tree_group = c.benchmark_group("parse_resource_tree");
    for (name, bytes) in &resources {
        tree_group.throughput(Throughput::Bytes(bytes.len() as u64));

        tree_group.bench_with_input(
            BenchmarkId::new("interpreter", name),
            bytes.as_slice(),
            |b, data| {
                b.iter(|| {
                    let tree = interp
                        .run(black_box(data))
                        .into_tree()
                        .expect("valid Fluent tree");
                    black_box(tree)
                });
            },
        );

        #[cfg(feature = "cranelift")]
        tree_group.bench_with_input(
            BenchmarkId::new("cranelift_jit", name),
            bytes.as_slice(),
            |b, data| {
                b.iter(|| {
                    let tree = jit
                        .run(black_box(data))
                        .into_tree()
                        .expect("valid Fluent tree");
                    black_box(tree)
                });
            },
        );
    }
    tree_group.finish();
}

fn bench_parse_ctx(c: &mut Criterion) {
    let contexts = load_contexts();
    let interp = InterpreterCompiler
        .compile(build_fluent_parser_set())
        .expect("Fluent grammar should compile for interpreter");

    #[cfg(feature = "cranelift")]
    let jit = JitCompiler::new()
        .compile(build_fluent_parser_set())
        .expect("Fluent grammar should JIT-compile");

    let mut events_group = c.benchmark_group("parse_ctx");
    for (name, files) in &contexts {
        let total_bytes: usize = files.iter().map(Vec::len).sum();
        events_group.throughput(Throughput::Bytes(total_bytes as u64));

        events_group.bench_with_input(BenchmarkId::new("interpreter", name), files, |b, ctx| {
            b.iter(|| {
                let mut total = 0usize;
                for file in ctx {
                    total += interp.run(black_box(file.as_slice())).count();
                }
                black_box(total)
            });
        });

        #[cfg(feature = "cranelift")]
        events_group.bench_with_input(BenchmarkId::new("cranelift_jit", name), files, |b, ctx| {
            b.iter(|| {
                let mut total = 0usize;
                for file in ctx {
                    total += jit.run(black_box(file.as_slice())).count();
                }
                black_box(total)
            });
        });
    }
    events_group.finish();

    let mut tree_group = c.benchmark_group("parse_ctx_tree");
    for (name, files) in &contexts {
        let total_bytes: usize = files.iter().map(Vec::len).sum();
        tree_group.throughput(Throughput::Bytes(total_bytes as u64));

        tree_group.bench_with_input(BenchmarkId::new("interpreter", name), files, |b, ctx| {
            b.iter(|| {
                for file in ctx {
                    let tree = interp
                        .run(black_box(file.as_slice()))
                        .into_tree()
                        .expect("valid Fluent tree");
                    black_box(tree);
                }
            });
        });

        #[cfg(feature = "cranelift")]
        tree_group.bench_with_input(BenchmarkId::new("cranelift_jit", name), files, |b, ctx| {
            b.iter(|| {
                for file in ctx {
                    let tree = jit
                        .run(black_box(file.as_slice()))
                        .into_tree()
                        .expect("valid Fluent tree");
                    black_box(tree);
                }
            });
        });
    }
    tree_group.finish();
}

fn bench_compile_fluent(c: &mut Criterion) {
    let mut group = c.benchmark_group("compile_fluent");
    let parser_set = build_fluent_parser_set();

    group.bench_function("interpreter", |b| {
        b.iter(|| {
            let program = InterpreterCompiler
                .compile(black_box(parser_set.clone()))
                .expect("valid grammar");
            black_box(program)
        });
    });

    #[cfg(feature = "cranelift")]
    group.bench_function("cranelift_jit", |b| {
        let compiler = JitCompiler::new();
        b.iter(|| {
            let program = compiler
                .compile(black_box(parser_set.clone()))
                .expect("valid grammar");
            black_box(program)
        });
    });

    group.finish();
}

#[cfg(feature = "cranelift")]
fn bench_jit_opt_levels(c: &mut Criterion) {
    let contexts = load_contexts();
    let (_, browser_files) = contexts
        .iter()
        .find(|(name, _)| *name == "browser")
        .expect("browser context exists");
    let total_bytes: usize = browser_files.iter().map(Vec::len).sum();
    let parser_set = build_fluent_parser_set();

    let levels = [
        ("none", OptLevel::None),
        ("speed", OptLevel::Speed),
        ("speed_and_size", OptLevel::SpeedAndSize),
    ];

    let mut parse_group = c.benchmark_group("jit_opt_levels_browser");
    parse_group.throughput(Throughput::Bytes(total_bytes as u64));
    for (label, level) in levels {
        let jit = JitCompiler::new()
            .with_opt_level(level)
            .compile(parser_set.clone())
            .expect("JIT compile");
        parse_group.bench_with_input(BenchmarkId::new("events", label), browser_files, |b, ctx| {
            b.iter(|| {
                let mut total = 0usize;
                for file in ctx {
                    total += jit.run(black_box(file.as_slice())).count();
                }
                black_box(total)
            });
        });
        parse_group.bench_with_input(BenchmarkId::new("tree", label), browser_files, |b, ctx| {
            b.iter(|| {
                for file in ctx {
                    let tree = jit
                        .run(black_box(file.as_slice()))
                        .into_tree()
                        .expect("valid Fluent tree");
                    black_box(tree);
                }
            });
        });
    }
    parse_group.finish();

    let (_, prefs_files) = contexts
        .iter()
        .find(|(name, _)| *name == "preferences")
        .expect("preferences context exists");
    let prefs_bytes: usize = prefs_files.iter().map(Vec::len).sum();
    let interp = InterpreterCompiler
        .compile(parser_set.clone())
        .expect("interpreter compile");

    let mut prefs_group = c.benchmark_group("jit_opt_levels_preferences");
    prefs_group.throughput(Throughput::Bytes(prefs_bytes as u64));
    prefs_group.bench_with_input(
        BenchmarkId::new("events", "interpreter"),
        prefs_files,
        |b, ctx| {
            b.iter(|| {
                let mut total = 0usize;
                for file in ctx {
                    total += interp.run(black_box(file.as_slice())).count();
                }
                black_box(total)
            });
        },
    );
    prefs_group.bench_with_input(
        BenchmarkId::new("tree", "interpreter"),
        prefs_files,
        |b, ctx| {
            b.iter(|| {
                for file in ctx {
                    let tree = interp
                        .run(black_box(file.as_slice()))
                        .into_tree()
                        .expect("valid Fluent tree");
                    black_box(tree);
                }
            });
        },
    );
    for (label, level) in levels {
        let jit = JitCompiler::new()
            .with_opt_level(level)
            .compile(parser_set.clone())
            .expect("JIT compile");
        prefs_group.bench_with_input(BenchmarkId::new("events", label), prefs_files, |b, ctx| {
            b.iter(|| {
                let mut total = 0usize;
                for file in ctx {
                    total += jit.run(black_box(file.as_slice())).count();
                }
                black_box(total)
            });
        });
        prefs_group.bench_with_input(BenchmarkId::new("tree", label), prefs_files, |b, ctx| {
            b.iter(|| {
                for file in ctx {
                    let tree = jit
                        .run(black_box(file.as_slice()))
                        .into_tree()
                        .expect("valid Fluent tree");
                    black_box(tree);
                }
            });
        });
    }
    prefs_group.finish();

    let mut compile_group = c.benchmark_group("jit_opt_levels_compile");
    for (label, level) in levels {
        let compiler = JitCompiler::new().with_opt_level(level);
        compile_group.bench_function(label, |b| {
            b.iter(|| {
                let program = compiler
                    .compile(black_box(parser_set.clone()))
                    .expect("JIT compile");
                black_box(program)
            });
        });
    }
    compile_group.finish();
}

#[cfg(not(feature = "cranelift"))]
fn bench_jit_opt_levels(_c: &mut Criterion) {}

#[cfg(feature = "cranelift")]
fn bench_ebnf_fluent(c: &mut Criterion) {
    let fluent_ebnf = include_str!("../tests/fluent.ebnf");
    let contexts = load_contexts();
    let (_, browser_files) = contexts
        .iter()
        .find(|(name, _)| *name == "browser")
        .expect("browser context exists");
    let total_bytes: usize = browser_files.iter().map(Vec::len).sum();

    let interp = bunce::ebnf::compile(fluent_ebnf, &InterpreterCompiler)
        .expect("Fluent EBNF should compile for interpreter");
    let jit = bunce::ebnf::compile(fluent_ebnf, &JitCompiler::new())
        .expect("Fluent EBNF should JIT-compile");

    let mut group = c.benchmark_group("ebnf_fluent_browser");
    group.throughput(Throughput::Bytes(total_bytes as u64));

    group.bench_with_input(
        BenchmarkId::new("events", "interpreter"),
        browser_files,
        |b, ctx| {
            b.iter(|| {
                let mut total = 0usize;
                for file in ctx {
                    total += interp.run(black_box(file.as_slice())).count();
                }
                black_box(total)
            });
        },
    );
    group.bench_with_input(
        BenchmarkId::new("events", "cranelift_jit"),
        browser_files,
        |b, ctx| {
            b.iter(|| {
                let mut total = 0usize;
                for file in ctx {
                    total += jit.run(black_box(file.as_slice())).count();
                }
                black_box(total)
            });
        },
    );
    group.bench_with_input(
        BenchmarkId::new("tree", "interpreter"),
        browser_files,
        |b, ctx| {
            b.iter(|| {
                for file in ctx {
                    let tree = interp
                        .run(black_box(file.as_slice()))
                        .into_tree()
                        .expect("valid Fluent tree");
                    black_box(tree);
                }
            });
        },
    );
    group.bench_with_input(
        BenchmarkId::new("tree", "cranelift_jit"),
        browser_files,
        |b, ctx| {
            b.iter(|| {
                for file in ctx {
                    let tree = jit
                        .run(black_box(file.as_slice()))
                        .into_tree()
                        .expect("valid Fluent tree");
                    black_box(tree);
                }
            });
        },
    );

    group.finish();
}

#[cfg(not(feature = "cranelift"))]
fn bench_ebnf_fluent(_c: &mut Criterion) {}

fn bench_ebnf_parse(c: &mut Criterion) {
    let fluent_ebnf = include_str!("../tests/fluent.ebnf");
    let mut group = c.benchmark_group("ebnf_parse_fluent");
    group.throughput(Throughput::Bytes(fluent_ebnf.len() as u64));
    group.bench_function("parse", |b| {
        b.iter(|| {
            let set = bunce::ebnf::parse(black_box(fluent_ebnf)).expect("valid Fluent EBNF");
            black_box(set)
        });
    });
    group.finish();
}

criterion_group!(
    benches,
    bench_parse_resource,
    bench_parse_ctx,
    bench_compile_fluent,
    bench_jit_opt_levels,
    bench_ebnf_fluent,
    bench_ebnf_parse
);
criterion_main!(benches);
