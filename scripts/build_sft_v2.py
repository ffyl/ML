#!/usr/bin/env python3
"""Build a balanced SFT v2 source dataset without modifying existing datasets.

The builder takes the already token-budgeted 512 records as a base, drops the
synthetic Rust boilerplate and structurally unbalanced code fragments, samples
a compact mix of continuations, and adds a curated set of short Rust Q&A and
small coding tasks.

Outputs go to a new directory (by default
`data/octox_rust_pilot_v3/sft_v2_source/`) and are later passed through
`octox_sft_data prepare` for real-tokenizer verification and splitting.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clean_dpo import repeated_text, rust_scan  # noqa: E402

BASE_DIR = Path("data/octox_rust_pilot_v3/sft_prepared_512")
DEFAULT_OUTPUT = Path("data/octox_rust_pilot_v3/sft_v2_source")
SEED = 20261226


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# Each entry contributes up to five concise question/answer records.
CONCEPTS: list[dict[str, str]] = [
    {
        "name": "ownership",
        "summary": "Ownership is Rust's rule that every value has one owner and is dropped when that owner goes out of scope.",
        "use": "Use ownership to manage heap resources deterministically without a garbage collector.",
        "pitfall": "Moving a value transfers ownership, so the original variable cannot be used unless the type is Copy or the value is cloned.",
        "example": "let s = String::from(\"hello\");\nlet t = s; // s is moved into t\nprintln!(\"{t}\");",
    },
    {
        "name": "borrowing",
        "summary": "Borrowing lets code access a value through a reference without taking ownership of it.",
        "use": "Borrow when a function needs to read data but should leave ownership with the caller.",
        "pitfall": "Do not keep a mutable reference and another reference to the same value alive at the same time.",
        "example": "fn len(s: &str) -> usize {\n    s.len()\n}\nlet s = String::from(\"rust\");\nassert_eq!(len(&s), 4);",
    },
    {
        "name": "mutable borrowing",
        "summary": "A mutable borrow gives exclusive write access through `&mut T`.",
        "use": "Use `&mut T` when a function must modify a value without taking ownership.",
        "pitfall": "Rust allows only one mutable borrow and no shared borrows while that mutable borrow is active.",
        "example": "fn push(v: &mut Vec<i32>, x: i32) {\n    v.push(x);\n}\nlet mut v = Vec::new();\npush(&mut v, 1);",
    },
    {
        "name": "move semantics",
        "summary": "Move semantics means assigning or passing a non-Copy value transfers ownership instead of copying its data.",
        "use": "Moves avoid accidental deep copies and make resource ownership explicit.",
        "pitfall": "Using a moved value causes a compile error; borrow it or clone it when ownership must be shared.",
        "example": "let a = vec![1, 2, 3];\nlet b = a; // moved\n// println!(\"{a:?}\"); // error: value borrowed after move",
    },
    {
        "name": "the Copy trait",
        "summary": "`Copy` marks types whose values are duplicated implicitly by copying bits, such as integers and booleans.",
        "use": "Derive `Copy` for small plain-data types where implicit duplication is cheap and intended.",
        "pitfall": "A type cannot implement `Copy` if it implements `Drop` or contains non-Copy fields like `String`.",
        "example": "#[derive(Clone, Copy, Debug)]\nstruct Point { x: i32, y: i32 }\nlet p = Point { x: 1, y: 2 };\nlet q = p;\nprintln!(\"{p:?} {q:?}\");",
    },
    {
        "name": "the Clone trait",
        "summary": "`Clone` creates an explicit duplicate of a value, which may allocate or copy arbitrary data.",
        "use": "Call `.clone()` when you deliberately need an independent owned copy.",
        "pitfall": "Do not clone large values on every loop iteration when a borrow or `Rc`/`Arc` would avoid the cost.",
        "example": "let a = vec![String::from(\"x\")];\nlet b = a.clone();\nassert_eq!(a, b);",
    },
    {
        "name": "lifetimes",
        "summary": "Lifetimes are compile-time annotations that describe how long references remain valid.",
        "use": "Use explicit lifetimes when a function returns a reference whose validity depends on one of its inputs.",
        "pitfall": "A lifetime does not make data live longer; it only proves that the referenced data outlives the borrow.",
        "example": "fn longer<'a>(a: &'a str, b: &'a str) -> &'a str {\n    if a.len() >= b.len() { a } else { b }\n}",
    },
    {
        "name": "lifetime elision",
        "summary": "Lifetime elision is the compiler rule that lets common reference signatures omit explicit lifetime names.",
        "use": "Rely on elision for simple functions such as `fn first(s: &str) -> &str` to keep signatures readable.",
        "pitfall": "Elision cannot guess the output lifetime when there are multiple input references; add an explicit lifetime.",
        "example": "fn first_word(s: &str) -> &str {\n    s.split_whitespace().next().unwrap_or(\"\")\n}",
    },
    {
        "name": "references",
        "summary": "A reference `&T` is a borrowed pointer to a value owned elsewhere.",
        "use": "Use references in function parameters to avoid transferring ownership.",
        "pitfall": "A reference must never outlive the value it points to, and it cannot be null.",
        "example": "let n = 42;\nlet r = &n;\nassert_eq!(*r, 42);",
    },
    {
        "name": "mutable references",
        "summary": "A mutable reference `&mut T` permits changing a borrowed value.",
        "use": "Use `&mut T` for in-place updates such as sorting a slice or pushing into a vector.",
        "pitfall": "Do not create two mutable references to the same value in overlapping scopes.",
        "example": "let mut n = 1;\nlet r = &mut n;\n*r += 1;\nassert_eq!(n, 2);",
    },
    {
        "name": "slices",
        "summary": "A slice `[T]` is a dynamically sized view into a contiguous sequence of values.",
        "use": "Accept `&[T]` or `&str` in functions so callers can pass vectors, arrays, or subranges.",
        "pitfall": "A slice does not own its elements and is valid only while the underlying data is alive and not mutably borrowed.",
        "example": "fn sum(xs: &[i32]) -> i32 {\n    xs.iter().sum()\n}\nassert_eq!(sum(&[1, 2, 3]), 6);",
    },
    {
        "name": "String",
        "summary": "`String` is a growable, heap-allocated UTF-8 string that owns its contents.",
        "use": "Use `String` when you need to build, modify, or return owned text.",
        "pitfall": "Indexing a `String` by byte position does not compile because UTF-8 characters have variable width.",
        "example": "let mut s = String::from(\"hello\");\ns.push_str(\" world\");\nassert_eq!(s.len(), 11);",
    },
    {
        "name": "&str",
        "summary": "`&str` is a borrowed view of a UTF-8 string.",
        "use": "Prefer `&str` for read-only function parameters and string literals.",
        "pitfall": "Do not return a `&str` that points to a temporary `String` created inside the function.",
        "example": "fn greet(name: &str) -> String {\n    format!(\"Hello, {name}!\")\n}",
    },
    {
        "name": "Vec<T>",
        "summary": "`Vec<T>` is a growable, heap-allocated contiguous array that owns its elements.",
        "use": "Use `Vec<T>` when the number of elements can change at runtime.",
        "pitfall": "Do not hold a reference to a vector element across an operation that may reallocate the vector.",
        "example": "let mut v = vec![1, 2];\nv.push(3);\nassert_eq!(v, [1, 2, 3]);",
    },
    {
        "name": "HashMap<K, V>",
        "summary": "`HashMap<K, V>` stores key-value pairs using hashing for average-case constant-time lookup.",
        "use": "Use `HashMap` for fast lookup by key when iteration order does not matter.",
        "pitfall": "Keys must implement `Eq` and `Hash`, and iteration order is arbitrary.",
        "example": "use std::collections::HashMap;\nlet mut m = HashMap::new();\nm.insert(\"rust\", 1);\nassert_eq!(m.get(\"rust\"), Some(&1));",
    },
    {
        "name": "Option<T>",
        "summary": "`Option<T>` represents either `Some(value)` or the absence of a value `None`.",
        "use": "Use `Option` when a missing value is normal and not an error condition.",
        "pitfall": "Avoid calling `.unwrap()` in reusable code unless a panic is truly intended.",
        "example": "fn first(v: &[i32]) -> Option<i32> {\n    v.first().copied()\n}",
    },
    {
        "name": "Result<T, E>",
        "summary": "`Result<T, E>` represents either success `Ok(T)` or a recoverable error `Err(E)`.",
        "use": "Use `Result` for operations that can fail, especially I/O, parsing, and validation.",
        "pitfall": "Do not discard a `Result` with `let _ = ...` unless ignoring the error is deliberate and documented.",
        "example": "fn parse(s: &str) -> Result<i32, std::num::ParseIntError> {\n    s.parse()\n}",
    },
    {
        "name": "the question mark operator",
        "summary": "The `?` operator returns early from a function when a `Result` is `Err` or an `Option` is `None`.",
        "use": "Use `?` to propagate errors cleanly in functions returning `Result` or `Option`.",
        "pitfall": "The function using `?` must return a compatible type, or convert the error with `From`/`map_err`.",
        "example": "fn read_num(s: &str) -> Result<i32, std::num::ParseIntError> {\n    let n: i32 = s.parse()?;\n    Ok(n * 2)\n}",
    },
    {
        "name": "custom error types",
        "summary": "A custom error type is an enum or struct that represents a module's specific failure cases.",
        "use": "Use custom errors at API boundaries when callers need structured, matchable failure information.",
        "pitfall": "Implement `Display` and `std::error::Error` when the error should interoperate with `?` and boxed errors.",
        "example": "#[derive(Debug)]\nenum AppError { NotFound, InvalidInput }\nimpl std::fmt::Display for AppError {\n    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(f, \"{self:?}\") }\n}\nimpl std::error::Error for AppError {}",
    },
    {
        "name": "Box<T>",
        "summary": "`Box<T>` stores a value on the heap while keeping a fixed-size pointer on the stack.",
        "use": "Use `Box` for recursive data structures or to return a single owned trait object.",
        "pitfall": "`Box` provides ownership, not shared ownership, so it cannot be cloned across owners directly.",
        "example": "enum List { Cons(i32, Box<List>), Nil }\nlet list = List::Cons(1, Box::new(List::Nil));",
    },
    {
        "name": "Rc<T>",
        "summary": "`Rc<T>` provides single-threaded reference-counted shared ownership.",
        "use": "Use `Rc` for shared immutable data within one thread, such as a tree with shared subtrees.",
        "pitfall": "`Rc` is not `Send` or `Sync` and can leak memory if reference cycles are created.",
        "example": "use std::rc::Rc;\nlet a = Rc::new(vec![1, 2, 3]);\nlet b = Rc::clone(&a);\nassert_eq!(a.len(), b.len());",
    },
    {
        "name": "Arc<T>",
        "summary": "`Arc<T>` provides thread-safe reference-counted shared ownership.",
        "use": "Use `Arc` when ownership of immutable data must be shared across threads.",
        "pitfall": "`Arc<T>` only allows mutation if `T` provides interior mutability such as `Mutex` or `RwLock`.",
        "example": "use std::sync::Arc;\nlet data = Arc::new(vec![1, 2, 3]);\nlet clone = Arc::clone(&data);\nassert_eq!(clone.len(), 3);",
    },
    {
        "name": "RefCell<T>",
        "summary": "`RefCell<T>` moves borrow checking to runtime and allows mutable access through a shared reference.",
        "use": "Use `RefCell` for single-threaded interior mutability when borrow rules cannot be checked statically.",
        "pitfall": "Violating `RefCell` borrow rules panics at runtime instead of failing to compile.",
        "example": "use std::cell::RefCell;\nlet c = RefCell::new(1);\n*c.borrow_mut() += 1;\nassert_eq!(*c.borrow(), 2);",
    },
    {
        "name": "Cell<T>",
        "summary": "`Cell<T>` provides interior mutability for `Copy` types by copying values in and out.",
        "use": "Use `Cell` for small single-threaded mutable state that is read and replaced by value.",
        "pitfall": "`Cell` does not let you hold a reference to its contents.",
        "example": "use std::cell::Cell;\nlet c = Cell::new(1);\nc.set(c.get() + 1);\nassert_eq!(c.get(), 2);",
    },
    {
        "name": "Mutex<T>",
        "summary": "`Mutex<T>` allows safe mutable access to shared data from multiple threads by locking.",
        "use": "Use `Mutex` when several threads must modify the same value.",
        "pitfall": "Holding a mutex guard across a long operation or while waiting on another lock can serialize threads or deadlock.",
        "example": "use std::sync::Mutex;\nlet m = Mutex::new(0);\nlet mut guard = m.lock().unwrap();\n*guard += 1;",
    },
    {
        "name": "RwLock<T>",
        "summary": "`RwLock<T>` allows multiple concurrent readers or one exclusive writer.",
        "use": "Use `RwLock` when reads are much more frequent than writes and the workload benefits from parallel readers.",
        "pitfall": "Writer starvation and lock overhead can make `RwLock` slower than `Mutex` for short critical sections.",
        "example": "use std::sync::RwLock;\nlet lock = RwLock::new(1);\nlet reader = lock.read().unwrap();\nassert_eq!(*reader, 1);",
    },
    {
        "name": "threads",
        "summary": "Rust threads are OS threads created with `std::thread::spawn` that run concurrently.",
        "use": "Use threads for parallel CPU work or blocking tasks that should not block the main thread.",
        "pitfall": "Spawned threads are detached unless you keep their `JoinHandle` and call `join()`.",
        "example": "use std::thread;\nlet handle = thread::spawn(|| 1 + 1);\nassert_eq!(handle.join().unwrap(), 2);",
    },
    {
        "name": "channels",
        "summary": "Channels pass values between threads, typically using `std::sync::mpsc`.",
        "use": "Use channels to send messages from worker threads to an owner thread without sharing mutable state.",
        "pitfall": "The receiver exits once all senders are dropped; keep a sender alive if the receiver should keep waiting.",
        "example": "use std::sync::mpsc;\nlet (tx, rx) = mpsc::channel();\ntx.send(42).unwrap();\nassert_eq!(rx.recv().unwrap(), 42);",
    },
    {
        "name": "Send and Sync",
        "summary": "`Send` marks types that can be transferred across threads, and `Sync` marks types that can be shared by reference across threads.",
        "use": "Rely on these auto traits to let the compiler check thread-safety at compile time.",
        "pitfall": "Implementing `Send` or `Sync` manually for raw pointers is unsafe and requires a careful safety argument.",
        "example": "fn assert_send<T: Send>() {}\nfn assert_sync<T: Sync>() {}\nassert_send::<i32>();\nassert_sync::<i32>();",
    },
    {
        "name": "traits",
        "summary": "A trait defines shared behavior that types can implement.",
        "use": "Use traits to abstract over capabilities and write generic or dynamic code.",
        "pitfall": "Default methods can call required methods, but a trait cannot store fields.",
        "example": "trait Area { fn area(&self) -> f64; }\nstruct Square(f64);\nimpl Area for Square {\n    fn area(&self) -> f64 { self.0 * self.0 }\n}",
    },
    {
        "name": "trait objects",
        "summary": "A trait object such as `Box<dyn Trait>` stores a value of any type implementing the trait with dynamic dispatch.",
        "use": "Use trait objects when a collection or API must hold different concrete types behind one interface.",
        "pitfall": "Trait objects require object safety; generic methods or `Self` by value can prevent object safety.",
        "example": "trait Speak { fn speak(&self) -> String; }\nlet items: Vec<Box<dyn Speak>> = Vec::new();\nassert!(items.is_empty());",
    },
    {
        "name": "generics",
        "summary": "Generics let functions and types work with many concrete types while preserving static type checking.",
        "use": "Use generics for reusable algorithms and containers that should be monomorphized at compile time.",
        "pitfall": "Overusing generics can increase compile time and binary size; use trait objects when dynamic dispatch is enough.",
        "example": "fn identity<T>(x: T) -> T { x }\nassert_eq!(identity(5), 5);",
    },
    {
        "name": "where clauses",
        "summary": "A `where` clause declares trait bounds separately from a function's parameter list.",
        "use": "Use `where` to make complex generic signatures easier to read.",
        "pitfall": "A missing bound causes a compile error at the call site or inside the generic function.",
        "example": "fn largest<T>(items: &[T]) -> Option<&T>\nwhere\n    T: PartialOrd,\n{\n    items.iter().max_by(|a, b| a.partial_cmp(b).unwrap())\n}",
    },
    {
        "name": "associated types",
        "summary": "An associated type is a trait placeholder that an implementation fills with a concrete type.",
        "use": "Use associated types when each implementation has exactly one related type, such as `Iterator::Item`.",
        "pitfall": "Compared with generic parameters, associated types cannot vary per method call for the same implementing type.",
        "example": "trait Container {\n    type Item;\n    fn first(&self) -> Option<&Self::Item>;\n}",
    },
    {
        "name": "impl Trait",
        "summary": "`impl Trait` in argument position is shorthand for a generic bound, and in return position names an opaque concrete type.",
        "use": "Use `impl Trait` in return position for iterators or closures whose concrete type is hard to write.",
        "pitfall": "All return paths must return the same hidden concrete type.",
        "example": "fn evens(v: Vec<i32>) -> impl Iterator<Item = i32> {\n    v.into_iter().filter(|x| x % 2 == 0)\n}",
    },
    {
        "name": "enums",
        "summary": "An enum is a type that can hold one of several variants, optionally with associated data.",
        "use": "Use enums for closed sets of states or message types that should be matched exhaustively.",
        "pitfall": "Adding a new variant requires updating exhaustive `match` expressions.",
        "example": "enum Shape { Circle(f64), Rectangle(f64, f64) }\nlet s = Shape::Circle(1.0);\nassert!(matches!(s, Shape::Circle(_)));",
    },
    {
        "name": "pattern matching",
        "summary": "Pattern matching destructures values and selects behavior based on their shape.",
        "use": "Use `match`, `if let`, and `let ... else` to handle enums, tuples, and references clearly.",
        "pitfall": "Match arms must cover every possible value unless a wildcard `_` arm is present.",
        "example": "let x = Some(3);\nmatch x {\n    Some(n) if n > 2 => println!(\"big {n}\"),\n    Some(n) => println!(\"small {n}\"),\n    None => println!(\"none\"),\n}",
    },
    {
        "name": "structs",
        "summary": "A struct groups related fields into one named type.",
        "use": "Use structs to model domain data and implement behavior in `impl` blocks.",
        "pitfall": "Fields are private by default outside their module; expose methods or `pub` fields deliberately.",
        "example": "#[derive(Debug)]\nstruct User { name: String, active: bool }\nlet u = User { name: \"Ada\".into(), active: true };\nassert!(u.active);",
    },
    {
        "name": "modules and use",
        "summary": "Modules organize code into namespaces, and `use` imports paths into the current scope.",
        "use": "Use modules to group related types and functions and control visibility with `pub`.",
        "pitfall": "A private item cannot be accessed from a parent or sibling module even if it is imported with `use`.",
        "example": "mod math {\n    pub fn double(x: i32) -> i32 { x * 2 }\n}\nassert_eq!(math::double(3), 6);",
    },
    {
        "name": "Cargo",
        "summary": "Cargo is Rust's build system and package manager, handling builds, tests, dependencies, and features.",
        "use": "Use Cargo commands such as `cargo check`, `cargo test`, and `cargo build --release` for project workflows.",
        "pitfall": "Do not edit `Cargo.lock` by hand; let Cargo update it after changing `Cargo.toml`.",
        "example": "# Cargo.toml\n[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2021\"",
    },
    {
        "name": "Cargo features",
        "summary": "Cargo features are compile-time flags that enable optional dependencies or code paths.",
        "use": "Use features to make optional functionality opt-in and reduce default build size.",
        "pitfall": "Features should be additive; enabling a feature should not break code that already compiled without it.",
        "example": "[features]\ndefault = [\"std\"]\nstd = []\nextra = [\"dep:serde\"]",
    },
    {
        "name": "derive macros",
        "summary": "Derive macros generate trait implementations automatically, such as `Debug`, `Clone`, or `PartialEq`.",
        "use": "Use `#[derive(...)]` for straightforward, standard implementations to avoid boilerplate.",
        "pitfall": "Derived `Clone` performs a field-by-field clone and may be expensive for large nested data.",
        "example": "#[derive(Debug, Clone, PartialEq)]\nstruct Point { x: i32, y: i32 }",
    },
    {
        "name": "declarative macros",
        "summary": "Declarative macros use `macro_rules!` to match syntax patterns and expand to code at compile time.",
        "use": "Use `macro_rules!` for repetitive syntax transformations that functions cannot express.",
        "pitfall": "Macros operate on token trees, so hygiene and fragment specifiers must be chosen carefully.",
        "example": "macro_rules! square {\n    ($x:expr) => { $x * $x };\n}\nassert_eq!(square!(4), 16);",
    },
    {
        "name": "unsafe Rust",
        "summary": "`unsafe` enables operations the compiler cannot verify, such as dereferencing raw pointers or calling unsafe functions.",
        "use": "Use `unsafe` only in small, documented blocks with a clear invariant that callers must uphold.",
        "pitfall": "`unsafe` does not disable the borrow checker or make undefined behavior acceptable.",
        "example": "let x = 5;\nlet r = &x as *const i32;\nassert_eq!(unsafe { *r }, 5);",
    },
    {
        "name": "raw pointers",
        "summary": "Raw pointers `*const T` and `*mut T` are unchecked pointers that can be null and are not borrow-checked.",
        "use": "Use raw pointers only in FFI, low-level data structures, or performance-critical code with proven invariants.",
        "pitfall": "Dereferencing a raw pointer is unsafe and requires the pointer to be valid and properly aligned.",
        "example": "let mut x = 1;\nlet p = &mut x as *mut i32;\nunsafe { *p = 2; }\nassert_eq!(x, 2);",
    },
    {
        "name": "PhantomData",
        "summary": "`PhantomData<T>` marks that a type logically owns or uses `T` without storing a value of `T`.",
        "use": "Use `PhantomData` to express variance, drop-check behavior, and auto-trait bounds in generic wrappers.",
        "pitfall": "Removing `PhantomData` can change `Send`/`Sync` or lifetime behavior in subtle ways.",
        "example": "use std::marker::PhantomData;\nstruct Id<T> { value: u64, _marker: PhantomData<T> }\nlet id: Id<String> = Id { value: 1, _marker: PhantomData };",
    },
    {
        "name": "Drop",
        "summary": "The `Drop` trait runs cleanup code automatically when a value goes out of scope.",
        "use": "Implement `Drop` for types that own resources such as files, locks, or manual allocations.",
        "pitfall": "You cannot call `drop` methods manually in the usual way; use `std::mem::drop(value)` to drop early.",
        "example": "struct Noisy;\nimpl Drop for Noisy {\n    fn drop(&mut self) { println!(\"dropping\"); }\n}\n{ let _n = Noisy; }",
    },
    {
        "name": "Deref coercion",
        "summary": "Deref coercion automatically converts references like `&String` to `&str` or `&Vec<T>` to `&[T]` at call sites.",
        "use": "Implement `Deref` for smart pointers so they behave ergonomically like their target type.",
        "pitfall": "Do not implement `Deref` merely to mimic inheritance; it is intended for transparent dereferencing.",
        "example": "let s = String::from(\"hello\");\nlet r: &str = &s;\nassert_eq!(r.len(), 5);",
    },
    {
        "name": "iterators",
        "summary": "Iterators produce a sequence of items lazily through the `Iterator` trait.",
        "use": "Use iterator adapters such as `map`, `filter`, and `collect` to express data pipelines without manual indexing.",
        "pitfall": "Iterator adapters are lazy until consumed by `collect`, `sum`, `for`, or another terminal operation.",
        "example": "let sum: i32 = (1..=5).filter(|x| x % 2 == 1).sum();\nassert_eq!(sum, 9);",
    },
    {
        "name": "closures",
        "summary": "Closures are anonymous functions that can capture variables from their surrounding scope.",
        "use": "Use closures for short callbacks and iterator adapters.",
        "pitfall": "A closure cannot outlive borrowed captured variables unless it takes ownership with `move`.",
        "example": "let factor = 3;\nlet mul = |x: i32| x * factor;\nassert_eq!(mul(4), 12);",
    },
    {
        "name": "Fn, FnMut, and FnOnce",
        "summary": "`Fn`, `FnMut`, and `FnOnce` describe how a closure uses captured values: by shared reference, mutable reference, or by taking ownership.",
        "use": "Use the least restrictive bound that works: `Fn` for repeated calls, `FnMut` for mutation, `FnOnce` for consumption.",
        "pitfall": "Passing a closure to a function that requires `Fn` fails if the closure moves captured values out on each call.",
        "example": "fn call_twice<F: Fn(i32) -> i32>(f: F) -> i32 {\n    f(1) + f(2)\n}\nassert_eq!(call_twice(|x| x * 2), 6);",
    },
    {
        "name": "From and Into",
        "summary": "`From` defines a lossless conversion, and `Into` is its automatic reciprocal trait.",
        "use": "Implement `From` for conversions that cannot fail; use `TryFrom` for fallible conversions.",
        "pitfall": "Avoid implementing both `From` and `Into` directly because the blanket implementation creates overlap.",
        "example": "struct Meters(i32);\nimpl From<i32> for Meters {\n    fn from(v: i32) -> Self { Meters(v) }\n}\nlet m: Meters = 5.into();",
    },
    {
        "name": "Cow",
        "summary": "`Cow<'a, T>` is a clone-on-write smart pointer that holds either a borrowed or owned value.",
        "use": "Use `Cow` when a function usually borrows input but sometimes needs to allocate a modified copy.",
        "pitfall": "`Cow` requires the borrowed type to implement `ToOwned`, and mutating it may clone the full value.",
        "example": "use std::borrow::Cow;\nfn normalize(s: &str) -> Cow<'_, str> {\n    if s.contains(' ') { Cow::Owned(s.replace(' ', \"_\")) } else { Cow::Borrowed(s) }\n}",
    },
    {
        "name": "async/await",
        "summary": "`async` functions return a `Future`, and `.await` suspends the task until that future is ready.",
        "use": "Use async/await for high-concurrency I/O such as network servers and timers.",
        "pitfall": "Awaiting a future that blocks the executor thread can stall other tasks; use async-aware APIs.",
        "example": "async fn add(a: i32, b: i32) -> i32 { a + b }\n// Requires an executor such as tokio to run.",
    },
    {
        "name": "futures",
        "summary": "A `Future` is a lazy computation that can produce a value later; it does nothing until polled by an executor.",
        "use": "Use futures as the building block of async Rust and combine them with `.await` or combinators.",
        "pitfall": "Creating a future without polling or awaiting it does not run its code.",
        "example": "use std::future::Future;\nasync fn ready() -> i32 { 7 }\nfn assert_future<F: Future>(_: F) {}\nassert_future(ready());",
    },
    {
        "name": "Tokio",
        "summary": "Tokio is an asynchronous runtime that provides an executor, timers, I/O, and task scheduling for async Rust.",
        "use": "Use Tokio for network services and applications that need a production async runtime.",
        "pitfall": "Do not call blocking functions like `std::thread::sleep` inside async tasks; use `tokio::time::sleep` instead.",
        "example": "#[tokio::main]\nasync fn main() {\n    tokio::time::sleep(std::time::Duration::from_millis(1)).await;\n}",
    },
    {
        "name": "Pin and Unpin",
        "summary": "`Pin` guarantees that a value will not move in memory, which async state machines and self-referential types may require.",
        "use": "Use `Pin` in low-level async or FFI APIs; application code usually relies on `.await` without naming `Pin`.",
        "pitfall": "Most ordinary types are `Unpin`, so pinning them adds no protection against all moves.",
        "example": "use std::pin::Pin;\nlet value = 10;\nlet pinned = Pin::new(&value);\nassert_eq!(*pinned, 10);",
    },
    {
        "name": "interior mutability",
        "summary": "Interior mutability allows changing data through a shared reference using types such as `Cell`, `RefCell`, `Mutex`, or `RwLock`.",
        "use": "Use interior mutability when a shared API must mutate state and static borrow checking cannot express it directly.",
        "pitfall": "Each interior-mutability type has different thread-safety and runtime-checking trade-offs; choose deliberately.",
        "example": "use std::sync::Mutex;\nlet counter = Mutex::new(0);\n*counter.lock().unwrap() += 1;",
    },
]

COMPARISONS: list[tuple[str, str]] = [
    ("What is the difference between a mutex and a read-write lock?", "A mutex allows only one thread to access the data at a time. A read-write lock allows multiple readers at once or one writer exclusively, which helps when reads dominate and critical sections are long enough to benefit from concurrency."),
    ("What is the difference between String and &str in Rust?", "`String` owns a growable UTF-8 buffer on the heap. `&str` is a borrowed view of UTF-8 text and does not own it. Accept `&str` in function parameters and return `String` when you need to create or own text."),
    ("What is the difference between Option and Result?", "`Option<T>` represents an optional value that may be absent. `Result<T, E>` represents success or a recoverable error with details in `E`. Use `Option` for absence and `Result` for operations that can fail."),
    ("What is the difference between Box and Rc?", "`Box<T>` gives single ownership with heap allocation. `Rc<T>` gives shared ownership within one thread using a reference count. Use `Box` for indirection and `Rc` when multiple owners need to share immutable data."),
    ("What is the difference between Rc and Arc?", "`Rc<T>` is reference-counted shared ownership for a single thread and is not thread-safe. `Arc<T>` uses atomic reference counting and can be shared across threads when `T` is `Send` and `Sync`."),
    ("What is the difference between RefCell and Mutex?", "`RefCell<T>` provides runtime-checked interior mutability for one thread and panics on conflicting borrows. `Mutex<T>` provides thread-safe mutable access across threads by locking and returning a guard."),
    ("What is the difference between a Vec and a slice?", "`Vec<T>` owns a growable heap buffer. A slice `&[T]` borrows a contiguous range of elements and does not own them. Prefer slices in read-only function parameters for flexibility."),
    ("What is the difference between a trait and a trait object?", "A trait defines shared behavior and is usually used as a bound for static dispatch. A trait object such as `Box<dyn Trait>` erases the concrete type and uses dynamic dispatch at runtime."),
    ("What is the difference between generics and trait objects?", "Generics are monomorphized at compile time and avoid dynamic dispatch overhead. Trait objects use dynamic dispatch and allow heterogeneous collections, at the cost of an indirection and some optimizations."),
    ("What is the difference between moving and borrowing a value?", "Moving transfers ownership to the new variable or function. Borrowing passes a reference and leaves ownership with the original variable. Borrow when you only need temporary access; move when the receiver should own the value."),
    ("What is the difference between Clone and Copy?", "`Copy` is an implicit bitwise duplication for small types and keeps the original usable. `Clone` is an explicit `.clone()` call that may allocate or run custom code. Types implementing `Drop` cannot implement `Copy`."),
    ("What is the difference between unwrap and the question mark operator?", "`.unwrap()` panics if an `Option` is `None` or a `Result` is `Err`. The `?` operator returns the error or `None` to the caller, so it is the normal choice for recoverable errors."),
    ("Why should I use Arc<Mutex<T>> for shared mutable state across threads?", "`Arc` lets multiple threads share ownership of the same allocation, while `Mutex` ensures only one thread at a time can mutate the inner `T`. Together they provide safe shared mutable state, provided lock guards are not held longer than necessary."),
    ("What is the difference between a process and a thread?", "A process has its own address space and resources. Threads run within one process and share memory, so coordination is cheaper but requires synchronization to avoid data races."),
    ("What is the difference between the stack and the heap?", "The stack stores fixed-size local values with fast allocation and automatic cleanup. The heap stores dynamically sized or shared allocations addressed through pointers such as `Box`, `Vec`, or `String`."),
    ("What is the difference between impl Trait and dyn Trait?", "`impl Trait` in return position hides one concrete type chosen at compile time. `dyn Trait` erases the concrete type and uses dynamic dispatch, allowing multiple different concrete types in one collection."),
    ("What is the difference between From and Into?", "`From<T>` defines a conversion from `T`. `Into<T>` is the reciprocal trait and is implemented automatically when `From` exists. Implement `From` unless there is a specific reason to implement `Into` directly."),
    ("What is the difference between iter() and into_iter()?", "`.iter()` borrows the collection and yields references, leaving the collection usable. `.into_iter()` consumes the collection and yields owned values."),
    ("What is the difference between panic! and returning Result?", "`panic!` aborts normal control flow and is intended for unrecoverable bugs or broken invariants. `Result` reports recoverable errors to the caller so the program can handle them without crashing."),
    ("What is the difference between an async function and a thread?", "An async function returns a future that is cooperatively polled by an executor and is efficient for many concurrent I/O tasks. A thread is an OS-scheduled unit of execution suitable for parallelism and blocking work."),
]

EXTRA_QA: list[tuple[str, str]] = [
    ("Why does Rust borrow checker reject returning a reference to a local variable?", "A local variable is dropped when the function returns, so a reference to it would point to freed stack memory. Return an owned value such as `String`, `Vec<T>`, or a value type instead, or take a reference from a caller-provided input."),
    ("Why does my Rust code fail with 'cannot borrow as mutable'?", "The value is not declared `mut`, or another reference to the same value is still alive. Make the binding mutable with `let mut`, end the conflicting borrow earlier, or use interior mutability such as `RefCell`/`Mutex` only when shared mutation is truly needed."),
    ("How do I list files by modification time in Linux?", "Use `ls -lt` for the current directory, or `ls -lt --time-style=long-iso` for readable timestamps. Add `-a` to include hidden files and `-r` to reverse the order."),
    ("How do I show the 15 largest directories under /etc at depth 1?", "Use `du -h --max-depth=1 /etc | sort -hr | head -n 15`. The `du` command sums directory sizes, `sort -hr` sorts human-readable sizes in reverse order, and `head` keeps the first 15 lines."),
    ("What is the difference between a mutex and a read-write lock in Rust?", "Use `Mutex<T>` when one thread at a time should access the data and writes are common. Use `RwLock<T>` when reads dominate and multiple readers can run concurrently, but keep writer critical sections short and beware writer starvation."),
    ("Write a Rust function that adds two integers.", "```rust\nfn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n```\n`i32` is a good default integer type for small signed values."),
    ("Explain Rust ownership in two sentences.", "Every value in Rust has a single owner, and the value is dropped when that owner goes out of scope. Ownership can be moved or temporarily borrowed through references, which prevents use-after-free and double-free errors at compile time."),
    ("When should I use Result versus Option in Rust?", "Use `Option<T>` when a value may simply be absent. Use `Result<T, E>` when an operation can fail and the caller may need to inspect or report the error."),
]

CODE_TASKS: list[tuple[str, str]] = [
    ("Write a Rust function that adds two integers.", "```rust\nfn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n\nassert_eq!(add(2, 3), 5);\n```"),
    ("Write a Rust function that returns the factorial of a non-negative integer.", "```rust\nfn factorial(n: u32) -> u32 {\n    (1..=n).product()\n}\n\nassert_eq!(factorial(5), 120);\n```"),
    ("Write a Rust function that checks whether a number is even.", "```rust\nfn is_even(n: i32) -> bool {\n    n % 2 == 0\n}\n\nassert!(is_even(4));\nassert!(!is_even(3));\n```"),
    ("Write a Rust function that returns the maximum value in a slice.", "```rust\nfn max_value(xs: &[i32]) -> Option<i32> {\n    xs.iter().copied().max()\n}\n\nassert_eq!(max_value(&[3, 1, 4]), Some(4));\n```"),
    ("Write a Rust function that sums a slice of integers.", "```rust\nfn sum(xs: &[i32]) -> i32 {\n    xs.iter().sum()\n}\n\nassert_eq!(sum(&[1, 2, 3]), 6);\n```"),
    ("Write a Rust function that reverses a string.", "```rust\nfn reverse(s: &str) -> String {\n    s.chars().rev().collect()\n}\n\nassert_eq!(reverse(\"rust\"), \"tsur\");\n```"),
    ("Write a Rust function that counts words in a string.", "```rust\nfn word_count(s: &str) -> usize {\n    s.split_whitespace().count()\n}\n\nassert_eq!(word_count(\"rust is fun\"), 3);\n```"),
    ("Write a Rust function that returns the nth Fibonacci number.", "```rust\nfn fibonacci(n: u32) -> u64 {\n    let (mut a, mut b) = (0, 1);\n    for _ in 0..n {\n        let next = a + b;\n        a = b;\n        b = next;\n    }\n    a\n}\n\nassert_eq!(fibonacci(10), 55);\n```"),
    ("Write a Rust function that filters even numbers from a vector.", "```rust\nfn evens(xs: Vec<i32>) -> Vec<i32> {\n    xs.into_iter().filter(|x| x % 2 == 0).collect()\n}\n\nassert_eq!(evens(vec![1, 2, 3, 4]), vec![2, 4]);\n```"),
    ("Write a Rust function that maps strings to their lengths.", "```rust\nuse std::collections::HashMap;\n\nfn lengths(words: &[&str]) -> HashMap<String, usize> {\n    words.iter().map(|w| (w.to_string(), w.len())).collect()\n}\n```"),
    ("Write a Rust function that sorts a vector in ascending order.", "```rust\nfn sorted(mut xs: Vec<i32>) -> Vec<i32> {\n    xs.sort();\n    xs\n}\n\nassert_eq!(sorted(vec![3, 1, 2]), vec![1, 2, 3]);\n```"),
    ("Write a Rust function that swaps two mutable variables.", "```rust\nfn swap(a: &mut i32, b: &mut i32) {\n    std::mem::swap(a, b);\n}\n\nlet (mut x, mut y) = (1, 2);\nswap(&mut x, &mut y);\nassert_eq!((x, y), (2, 1));\n```"),
    ("Write a Rust function that reads a file into a String.", "```rust\nuse std::fs;\n\nfn read_file(path: &str) -> std::io::Result<String> {\n    fs::read_to_string(path)\n}\n```"),
    ("Write a Rust function that parses an integer and doubles it.", "```rust\nfn parse_and_double(s: &str) -> Result<i32, std::num::ParseIntError> {\n    let n: i32 = s.parse()?;\n    Ok(n * 2)\n}\n```"),
    ("Write a Rust struct with a constructor and a method.", "```rust\nstruct Point {\n    x: i32,\n    y: i32,\n}\n\nimpl Point {\n    fn new(x: i32, y: i32) -> Self {\n        Self { x, y }\n    }\n\n    fn manhattan(&self) -> i32 {\n        self.x.abs() + self.y.abs()\n    }\n}\n\nassert_eq!(Point::new(-2, 3).manhattan(), 5);\n```"),
    ("Write a Rust enum and match on its variants.", "```rust\nenum Status {\n    Ok,\n    Failed(String),\n}\n\nfn describe(status: Status) -> String {\n    match status {\n        Status::Ok => \"success\".to_string(),\n        Status::Failed(reason) => format!(\"failed: {reason}\"),\n    }\n}\n```"),
    ("Write a Rust trait with two implementations.", "```rust\ntrait Shape {\n    fn area(&self) -> f64;\n}\n\nstruct Square(f64);\nstruct Circle(f64);\n\nimpl Shape for Square {\n    fn area(&self) -> f64 { self.0 * self.0 }\n}\n\nimpl Shape for Circle {\n    fn area(&self) -> f64 { std::f64::consts::PI * self.0 * self.0 }\n}\n```"),
    ("Write a Rust generic function that returns the largest item.", "```rust\nfn largest<T: PartialOrd + Copy>(xs: &[T]) -> Option<T> {\n    xs.iter().copied().max_by(|a, b| a.partial_cmp(b).unwrap())\n}\n\nassert_eq!(largest(&[1, 5, 3]), Some(5));\n```"),
    ("Write a Rust function that counts occurrences of words in a string.", "```rust\nuse std::collections::HashMap;\n\nfn counts(s: &str) -> HashMap<&str, usize> {\n    let mut map = HashMap::new();\n    for word in s.split_whitespace() {\n        *map.entry(word).or_insert(0) += 1;\n    }\n    map\n}\n```"),
    ("Write a Rust function that checks if a slice contains a value.", "```rust\nfn contains<T: PartialEq>(xs: &[T], target: &T) -> bool {\n    xs.iter().any(|x| x == target)\n}\n\nassert!(contains(&[1, 2, 3], &2));\n```"),
    ("Write a Rust function that returns unique elements from a vector.", "```rust\nuse std::collections::HashSet;\n\nfn unique(xs: Vec<i32>) -> Vec<i32> {\n    let mut seen = HashSet::new();\n    xs.into_iter().filter(|x| seen.insert(*x)).collect()\n}\n\nassert_eq!(unique(vec![1, 2, 2, 3, 1]), vec![1, 2, 3]);\n```"),
    ("Write a Rust function that joins strings with commas.", "```rust\nfn join(words: &[&str]) -> String {\n    words.join(\", \")\n}\n\nassert_eq!(join(&[\"a\", \"b\", \"c\"]), \"a, b, c\");\n```"),
    ("Write a Rust function that returns the first element of a slice.", "```rust\nfn first<T>(xs: &[T]) -> Option<&T> {\n    xs.first()\n}\n\nassert_eq!(first(&[10, 20]), Some(&10));\nassert_eq!(first::<i32>(&[]), None);\n```"),
    ("Write a Rust function that removes whitespace from both ends of a string.", "```rust\nfn trim_both(s: &str) -> &str {\n    s.trim()\n}\n\nassert_eq!(trim_both(\"  rust  \"), \"rust\");\n```"),
    ("Write a Rust function that splits a string on commas.", "```rust\nfn split_commas(s: &str) -> Vec<&str> {\n    s.split(',').map(str::trim).collect()\n}\n\nassert_eq!(split_commas(\"a, b,c\"), vec![\"a\", \"b\", \"c\"]);\n```"),
    ("Write a Rust function that computes the average of a slice.", "```rust\nfn average(xs: &[f64]) -> Option<f64> {\n    if xs.is_empty() {\n        return None;\n    }\n    Some(xs.iter().sum::<f64>() / xs.len() as f64)\n}\n```"),
    ("Write a Rust function that checks if a string is a palindrome.", "```rust\nfn is_palindrome(s: &str) -> bool {\n    let chars: Vec<char> = s.chars().collect();\n    chars == chars.iter().rev().copied().collect::<Vec<_>>()\n}\n\nassert!(is_palindrome(\"level\"));\n```"),
    ("Write a Rust function that returns the longer of two string slices.", "```rust\nfn longer<'a>(a: &'a str, b: &'a str) -> &'a str {\n    if a.len() >= b.len() { a } else { b }\n}\n```"),
    ("Write a Rust function that repeats a string n times.", "```rust\nfn repeat(s: &str, n: usize) -> String {\n    s.repeat(n)\n}\n\nassert_eq!(repeat(\"ab\", 3), \"ababab\");\n```"),
    ("Write a Rust function that returns the index of a value in a slice.", "```rust\nfn index_of<T: PartialEq>(xs: &[T], target: &T) -> Option<usize> {\n    xs.iter().position(|x| x == target)\n}\n\nassert_eq!(index_of(&[1, 2, 3], &2), Some(1));\n```"),
    ("Write a Rust function that increments a shared counter in a thread.", "```rust\nuse std::sync::{Arc, Mutex};\nuse std::thread;\n\nlet counter = Arc::new(Mutex::new(0));\nlet c = Arc::clone(&counter);\nlet h = thread::spawn(move || {\n    *c.lock().unwrap() += 1;\n});\nh.join().unwrap();\nassert_eq!(*counter.lock().unwrap(), 1);\n```"),
    ("Write a Rust function that sends a value through a channel.", "```rust\nuse std::sync::mpsc;\nuse std::thread;\n\nfn send_value() -> i32 {\n    let (tx, rx) = mpsc::channel();\n    thread::spawn(move || tx.send(42).unwrap());\n    rx.recv().unwrap()\n}\n\nassert_eq!(send_value(), 42);\n```"),
    ("Write a Rust function that demonstrates a read-write lock.", "```rust\nuse std::sync::RwLock;\n\nfn bump(lock: &RwLock<i32>) {\n    let mut guard = lock.write().unwrap();\n    *guard += 1;\n}\n\nlet lock = RwLock::new(0);\nbump(&lock);\nassert_eq!(*lock.read().unwrap(), 1);\n```"),
    ("Write a Rust function that uses RefCell for mutable state.", "```rust\nuse std::cell::RefCell;\n\nfn increment(cell: &RefCell<i32>) {\n    *cell.borrow_mut() += 1;\n}\n\nlet cell = RefCell::new(0);\nincrement(&cell);\nassert_eq!(*cell.borrow(), 1);\n```"),
    ("Write a Rust function that uses Box for a recursive enum.", "```rust\nenum Expr {\n    Num(i32),\n    Add(Box<Expr>, Box<Expr>),\n}\n\nfn eval(expr: &Expr) -> i32 {\n    match expr {\n        Expr::Num(n) => *n,\n        Expr::Add(a, b) => eval(a) + eval(b),\n    }\n}\n```"),
    ("Write a Rust function that transforms a vector with map and filter.", "```rust\nfn doubled_evens(xs: Vec<i32>) -> Vec<i32> {\n    xs.into_iter().filter(|x| x % 2 == 0).map(|x| x * 2).collect()\n}\n\nassert_eq!(doubled_evens(vec![1, 2, 3, 4]), vec![4, 8]);\n```"),
    ("Write a Rust function that uses let-else to extract a value.", "```rust\nfn first_or_zero(xs: &[i32]) -> i32 {\n    let Some(&first) = xs.first() else {\n        return 0;\n    };\n    first\n}\n\nassert_eq!(first_or_zero(&[]), 0);\n```"),
    ("Write a Rust function that uses a custom error enum.", "```rust\n#[derive(Debug, PartialEq)]\nenum MathError { DivideByZero }\n\nfn divide(a: i32, b: i32) -> Result<i32, MathError> {\n    if b == 0 { Err(MathError::DivideByZero) } else { Ok(a / b) }\n}\n\nassert_eq!(divide(4, 2), Ok(2));\nassert_eq!(divide(4, 0), Err(MathError::DivideByZero));\n```"),
    ("Write a Rust function that converts a value with From.", "```rust\n#[derive(Debug, PartialEq)]\nstruct Meters(i32);\n\nimpl From<i32> for Meters {\n    fn from(value: i32) -> Self {\n        Meters(value)\n    }\n}\n\nassert_eq!(Meters::from(3), Meters(3));\n```"),
    ("Write a Rust function that returns an iterator of squares.", "```rust\nfn squares(n: u32) -> impl Iterator<Item = u32> {\n    (1..=n).map(|x| x * x)\n}\n\nassert_eq!(squares(3).collect::<Vec<_>>(), vec![1, 4, 9]);\n```"),
    ("Write a Rust function that takes a closure and applies it twice.", "```rust\nfn twice<F: Fn(i32) -> i32>(f: F, x: i32) -> i32 {\n    f(f(x))\n}\n\nassert_eq!(twice(|x| x + 1, 3), 5);\n```"),
    ("Write a Rust function that uses matches! to check an enum variant.", "```rust\nenum State { Ready, Running, Done }\n\nfn is_finished(state: State) -> bool {\n    matches!(state, State::Done)\n}\n\nassert!(is_finished(State::Done));\n```"),
    ("Write a Rust function that sorts a vector of strings by length.", "```rust\nfn sort_by_len(mut words: Vec<String>) -> Vec<String> {\n    words.sort_by_key(|w| w.len());\n    words\n}\n```"),
    ("Write a Rust function that returns the last element of a slice.", "```rust\nfn last<T>(xs: &[T]) -> Option<&T> {\n    xs.last()\n}\n\nassert_eq!(last(&[1, 2, 3]), Some(&3));\n```"),
    ("Write a Rust function that counts characters in a string.", "```rust\nfn char_count(s: &str) -> usize {\n    s.chars().count()\n}\n\nassert_eq!(char_count(\"héllo\"), 5);\n```"),
    ("Write a Rust function that checks whether a number is prime.", "```rust\nfn is_prime(n: u32) -> bool {\n    if n < 2 { return false; }\n    (2..n).all(|d| n % d != 0)\n}\n\nassert!(is_prime(7));\nassert!(!is_prime(8));\n```"),
    ("Write a Rust function that returns a value from a HashMap or inserts a default.", "```rust\nuse std::collections::HashMap;\n\nfn get_or_insert(map: &mut HashMap<String, i32>, key: &str) -> i32 {\n    *map.entry(key.to_string()).or_insert(0)\n}\n```"),
    ("Write a Rust function that modifies a vector through a mutable reference.", "```rust\nfn add_one_all(xs: &mut Vec<i32>) {\n    for x in xs {\n        *x += 1;\n    }\n}\n\nlet mut xs = vec![1, 2];\nadd_one_all(&mut xs);\nassert_eq!(xs, vec![2, 3]);\n```"),
]


def make_curated_qa() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []

    def add(instruction: str, output: str) -> None:
        rows.append({"instruction": instruction, "output": output})

    for item in CONCEPTS:
        name = item["name"]
        add(f"What is {name} in Rust?", item["summary"])
        add(f"Explain {name} in Rust briefly.", f"{item['summary']} {item['use']}")
        add(f"When should I use {name} in Rust?", item["use"])
        add(f"What common mistake should I avoid with {name} in Rust?", item["pitfall"])
        add(f"Show a short Rust example of {name}.", item["example"])
        add(f"How does {name} work in Rust?", item["summary"])
        add(f"What problem does {name} solve in Rust?", f"{item['summary']} {item['use']}")
        add(f"What is a key rule for {name} in Rust?", item["pitfall"])
        add(f"Give a quick tip for using {name} in Rust.", item["pitfall"])

    for question, answer in COMPARISONS:
        add(question, answer)
    for question, answer in EXTRA_QA:
        add(question, answer)
    for question, answer in CODE_TASKS:
        add(question, answer)

    # Deduplicate exact instruction/output pairs while keeping order.
    seen: set[tuple[str, str]] = set()
    unique: list[dict[str, str]] = []
    for row in rows:
        key = (row["instruction"], row["output"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)
    return unique


def classify(record: dict[str, Any]) -> str:
    instruction = record["instruction"].strip()
    context = (record.get("context") or "").strip()
    if instruction == "Continue the following text naturally.":
        return "continuation_text"
    if instruction == "Continue the following code naturally.":
        return "continuation_code"
    if instruction.startswith("Write ") and "source code for the file" in instruction:
        return "language_file"
    if context.startswith("You are a Linux shell assistant."):
        return "linux_dialogue"
    return "rust_other"


def code_balanced(record: dict[str, Any], category: str) -> bool:
    output = record["output"]
    if repeated_text(output):
        return False
    if category == "continuation_code":
        source = (record.get("input") or "") + "\n" + output
    else:
        source = output
    depth, minimum, _ = rust_scan(source)
    return depth == 0 and minimum >= 0


def select_split(
    rows: list[dict[str, Any]],
    curated: list[dict[str, str]],
    limits: dict[str, int],
    seed: int,
    split: str,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rng = random.Random(seed + (0 if split == "train" else 17))
    buckets: dict[str, list[dict[str, Any]]] = {}
    dropped: Counter[str] = Counter()
    for row in rows:
        category = classify(row)
        if category == "rust_other":
            dropped["synthetic_rust_other"] += 1
            continue
        if category in ("continuation_code", "language_file") and not code_balanced(row, category):
            dropped[f"{category}_unbalanced_or_repeated"] += 1
            continue
        buckets.setdefault(category, []).append(row)

    selected: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for category in ("linux_dialogue", "continuation_text", "continuation_code", "language_file"):
        bucket = buckets.get(category, [])
        limit = min(limits.get(category, len(bucket)), len(bucket))
        if limit == 0:
            counts[category] = 0
            continue
        rng.shuffle(bucket)
        chosen = bucket[:limit]
        chosen.sort(key=lambda r: json.dumps(r, ensure_ascii=False, sort_keys=True))
        selected.extend(chosen)
        counts[category] = len(chosen)
        if len(bucket) > limit:
            dropped[f"{category}_sampled_out"] += len(bucket) - limit

    qa_rng = random.Random(seed + (0 if split == "train" else 31))
    qa = list(curated)
    qa_rng.shuffle(qa)
    selected.extend(qa)
    counts["curated_qa"] = len(qa)

    # Deterministic shuffle so categories are mixed within each batch.
    rng.shuffle(selected)
    return selected, {**counts, **dict(dropped)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=BASE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    train_path = args.base_dir / "sft_train.jsonl"
    val_path = args.base_dir / "sft_validation.jsonl"
    if not train_path.is_file() or not val_path.is_file():
        print(f"missing prepared source files in {args.base_dir}", file=sys.stderr)
        return 1
    if args.output_dir.exists() and not args.dry_run:
        print(f"refusing to overwrite existing output dir: {args.output_dir}", file=sys.stderr)
        return 1

    train_rows = [json.loads(line) for line in train_path.open() if line.strip()]
    val_rows = [json.loads(line) for line in val_path.open() if line.strip()]
    curated_all = make_curated_qa()
    qa_rng = random.Random(args.seed + 99)
    qa_shuffled = list(curated_all)
    qa_rng.shuffle(qa_shuffled)
    val_qa_count = max(1, len(qa_shuffled) // 20)
    val_curated = qa_shuffled[:val_qa_count]
    train_curated = qa_shuffled[val_qa_count:]

    # Keep validation representative but small enough for frequent checks.
    train_limits = {
        "linux_dialogue": 3000,
        "continuation_text": 10000,
        "continuation_code": 1860,
        "language_file": 9000,
    }
    val_limits = {
        "linux_dialogue": 200,
        "continuation_text": 600,
        "continuation_code": 112,
        "language_file": 550,
    }
    selected_train, train_report = select_split(
        train_rows, train_curated, train_limits, args.seed, "train"
    )
    selected_val, val_report = select_split(
        val_rows, val_curated, val_limits, args.seed, "validation"
    )
    report = {
        "source_train": str(train_path),
        "source_validation": str(val_path),
        "source_train_sha256": sha256_file(train_path),
        "source_validation_sha256": sha256_file(val_path),
        "seed": args.seed,
        "curated_qa_total": len(curated_all),
        "curated_qa_train": len(train_curated),
        "curated_qa_validation": len(val_curated),
        "train": {
            "records": len(selected_train),
            "selection": train_report,
            "sha256": hashlib.sha256(
                "".join(
                    json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"
                    for r in selected_train
                ).encode()
            ).hexdigest(),
        },
        "validation": {
            "records": len(selected_val),
            "selection": val_report,
            "sha256": hashlib.sha256(
                "".join(
                    json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"
                    for r in selected_val
                ).encode()
            ).hexdigest(),
        },
    }
    if args.dry_run:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=False)
    for name, rows in (("sft_train.jsonl", selected_train), ("sft_validation.jsonl", selected_val)):
        path = args.output_dir / name
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    report_path = args.output_dir / "build_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
