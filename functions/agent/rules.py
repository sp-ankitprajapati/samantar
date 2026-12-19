"""Rule-based proposer: adds OpenMP without any AI model.

Samantar uses it when the AI agent is unavailable (for example while Amazon
Bedrock access is still being enabled on an account) or when the user asks
for it. It parses the program with pycparser, looks at the loops around the
hot lines from the profile, and adds `#pragma omp parallel for` where a few
simple rules say the iterations are independent:

* every array written in the loop is indexed by the loop variable in a simple
  (affine) way, and is only read back at the same index;
* every outside scalar written in the loop is either a running total
  (sum, product, max or min: a reduction) or is set at the top of each
  iteration before it is read (private);
* the loop does not print, call rand(), return, break out, or call one of the
  program's own functions that changes global state.

Updates like hist[b]++ with a computed index become an array reduction when
the array's length can be read from its malloc/calloc, and atomic updates
otherwise. Rows that cost very different amounts (an inner while loop, or a
triangular inner loop) get schedule(dynamic).

These rules are deliberately simple and can be wrong. That is fine: like the
AI agent, this proposer cannot approve its own work. The verifier still
compiles every candidate, runs the data-race detector and compares the output
with the serial program before anything is shown as safe.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from pycparser import c_ast, c_generator, c_parser

PRELUDE = (
    "typedef unsigned long size_t; typedef long ssize_t; typedef long ptrdiff_t; "
    "typedef long intptr_t; typedef unsigned long uintptr_t; typedef struct _FILE FILE; "
    "typedef signed char int8_t; typedef unsigned char uint8_t; typedef short int16_t; "
    "typedef unsigned short uint16_t; typedef int int32_t; typedef unsigned int uint32_t; "
    "typedef long int64_t; typedef unsigned long uint64_t; typedef long clock_t; typedef long time_t; "
    "typedef _Bool bool; typedef int wchar_t; typedef struct _omp_lock omp_lock_t; "
    "typedef struct _va_list *va_list; typedef long off_t;\n"
)

# Calls that make a loop unsafe to run in parallel as it is.
UNSAFE_CALLS = {
    "printf", "fprintf", "puts", "putchar", "fputs", "fputc", "putc", "fwrite", "fread", "fflush",
    "scanf", "fscanf", "sscanf", "getchar", "fgets", "gets", "fgetc", "getc", "fopen", "fclose",
    "rand", "srand", "random", "srandom", "drand48", "srand48", "lrand48", "rand_r",
    "exit", "abort", "strtok", "perror", "system", "setjmp", "longjmp",
}
UPDATE_OPS = {"+=": "+", "-=": "+", "*=": "*"}
_gen = c_generator.CGenerator()


class RulesError(Exception):
    """The program could not be analysed (for example it does not parse)."""


def to_c(node) -> str:
    return _gen.visit(node)


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------

def strip_comments(source: str) -> str:
    """Replace comments with spaces, keeping newlines so line numbers stay put."""
    out, i, n = [], 0, len(source)
    while i < n:
        c = source[i]
        if c in "\"'":
            j = i + 1
            while j < n and source[j] != c:
                j += 2 if source[j] == "\\" else 1
            out.append(source[i:j + 1])
            i = j + 1
        elif source.startswith("/*", i):
            j = source.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append(re.sub(r"[^\n]", " ", source[i:j]))
            i = j
        elif source.startswith("//", i):
            j = source.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i))
            i = j
        else:
            out.append(c)
            i += 1
    return "".join(out)


def blank_preprocessor(source: str) -> str:
    lines = source.split("\n")
    in_directive = False
    for k, line in enumerate(lines):
        if in_directive or line.lstrip().startswith("#"):
            in_directive = line.rstrip().endswith("\\")
            lines[k] = ""
    return "\n".join(lines)


def parse(source: str) -> c_ast.FileAST:
    text = PRELUDE + '#line 1 "program.c"\n' + blank_preprocessor(strip_comments(source))
    try:
        return c_parser.CParser().parse(text, filename="program.c")
    except Exception as exc:  # pycparser raises ParseError, but be safe
        raise RulesError(f"could not parse the program: {exc}") from exc


# --------------------------------------------------------------------------
# Small AST helpers
# --------------------------------------------------------------------------

def walk(node):
    """Yield node and every node below it, in source order."""
    yield node
    for _, child in node.children():
        yield from walk(child)


def ids_in(node) -> set[str]:
    return {n.name for n in walk(node) if isinstance(n, c_ast.ID)}


def last_line(node) -> int:
    return max((n.coord.line for n in walk(node) if getattr(n, "coord", None)), default=0)


def array_root(node):
    """For a[i][j] return (ID a, [i, j]); otherwise (None, [])."""
    indices = []
    while isinstance(node, c_ast.ArrayRef):
        indices.insert(0, node.subscript)
        node = node.name
    return (node if isinstance(node, c_ast.ID) else None), indices


def affine(expr, var: str, aliases: dict) -> str:
    """'var' if expr is affine in var with var present, 'const' if var is absent, else 'no'."""
    if isinstance(expr, c_ast.ID):
        if expr.name == var:
            return "var"
        if expr.name in aliases:
            return affine(aliases[expr.name], var, aliases)
        return "const"
    if isinstance(expr, c_ast.Constant):
        return "const"
    if isinstance(expr, c_ast.Cast):
        return affine(expr.expr, var, aliases)
    if isinstance(expr, c_ast.BinaryOp) and expr.op in "+-*":
        left, right = affine(expr.left, var, aliases), affine(expr.right, var, aliases)
        if "no" in (left, right):
            return "no"
        if expr.op == "*" and left == right == "var":
            return "no"
        return "var" if "var" in (left, right) else "const"
    if var in ids_in(expr) or any(a in ids_in(expr) for a in aliases):
        return "no"
    return "const"


@dataclass
class Write:
    name: str
    kind: str          # "scalar" or "array"
    op: str            # "=", "+=", "-=", "*=", "++", "--", ...
    node: c_ast.Node   # the Assignment or UnaryOp
    indices: list = field(default_factory=list)
    stmt_line: int = 0


@dataclass
class Plan:
    loop: c_ast.For
    var: str
    clauses: list[str]
    schedule: str | None
    atomics: list[int]            # original line numbers that need "#pragma omp atomic"
    notes: list[str]              # plain-English reasons, one per decision


# --------------------------------------------------------------------------
# Program-level facts
# --------------------------------------------------------------------------

class Program:
    def __init__(self, ast: c_ast.FileAST):
        self.ast = ast
        self.functions = {e.decl.name: e for e in ast.ext if isinstance(e, c_ast.FuncDef)}
        self.globals = {e.name for e in ast.ext
                        if isinstance(e, c_ast.Decl) and e.name
                        and not isinstance(e.type, c_ast.FuncDecl)}
        self.impure = self._impure_functions()

    def _impure_functions(self) -> set[str]:
        impure = set()
        for name, fn in self.functions.items():
            local = {n.name for n in walk(fn.body) if isinstance(n, c_ast.Decl) and n.name}
            local |= {p.name for p in (fn.decl.type.args.params if fn.decl.type.args else [])
                      if getattr(p, "name", None)}
            for n in walk(fn.body):
                target = None
                if isinstance(n, c_ast.Assignment):
                    target = n.lvalue
                elif isinstance(n, c_ast.UnaryOp) and n.op in ("++", "--", "p++", "p--"):
                    target = n.expr
                if target is not None:
                    root = target
                    while isinstance(root, (c_ast.ArrayRef, c_ast.StructRef)):
                        root = root.name
                    if isinstance(root, c_ast.ID) and root.name in self.globals and root.name not in local:
                        impure.add(name)
                if isinstance(n, c_ast.FuncCall) and isinstance(n.name, c_ast.ID) and n.name.name in UNSAFE_CALLS:
                    impure.add(name)
        changed = True
        while changed:  # a function that calls an impure function is impure too
            changed = False
            for name, fn in self.functions.items():
                if name in impure:
                    continue
                calls = {n.name.name for n in walk(fn.body)
                         if isinstance(n, c_ast.FuncCall) and isinstance(n.name, c_ast.ID)}
                if calls & impure:
                    impure.add(name)
                    changed = True
        return impure

    def array_length(self, fn: c_ast.FuncDef, name: str) -> str | None:
        """Length of a local or global array, from its declaration or malloc/calloc."""
        for node in list(walk(fn)) + list(self.ast.ext):
            if isinstance(node, c_ast.Decl) and node.name == name:
                if isinstance(node.type, c_ast.ArrayDecl) and node.type.dim is not None:
                    return ""  # whole array: reduction(+:name)
                if isinstance(node.type, c_ast.PtrDecl) and node.init is not None:
                    return alloc_length(node.init)
            if isinstance(node, c_ast.Assignment) and node.op == "=" and \
                    isinstance(node.lvalue, c_ast.ID) and node.lvalue.name == name:
                length = alloc_length(node.rvalue)
                if length:
                    return length
        return None


def alloc_length(expr) -> str | None:
    while isinstance(expr, c_ast.Cast):
        expr = expr.expr
    if not (isinstance(expr, c_ast.FuncCall) and isinstance(expr.name, c_ast.ID) and expr.args):
        return None
    args = expr.args.exprs
    if expr.name.name == "calloc" and len(args) == 2:
        return to_c(args[0])
    if expr.name.name == "malloc" and len(args) == 1:
        arg = args[0]
        if isinstance(arg, c_ast.BinaryOp) and arg.op == "*":
            if isinstance(arg.right, c_ast.UnaryOp) and arg.right.op == "sizeof":
                return to_c(arg.left)
            if isinstance(arg.left, c_ast.UnaryOp) and arg.left.op == "sizeof":
                return to_c(arg.right)
    return None


# --------------------------------------------------------------------------
# Loop analysis
# --------------------------------------------------------------------------

def loop_variable(loop: c_ast.For) -> str | None:
    init, cond, nxt = loop.init, loop.cond, loop.next
    var = None
    if isinstance(init, c_ast.DeclList) and len(init.decls) == 1:
        var = init.decls[0].name
    elif isinstance(init, c_ast.Assignment) and init.op == "=" and isinstance(init.lvalue, c_ast.ID):
        var = init.lvalue.name
    if var is None:
        return None
    if not (isinstance(cond, c_ast.BinaryOp) and cond.op in ("<", "<=", ">", ">=", "!=")
            and var in ids_in(cond)):
        return None
    ok_next = (isinstance(nxt, c_ast.UnaryOp) and nxt.op in ("++", "--", "p++", "p--")
               and isinstance(nxt.expr, c_ast.ID) and nxt.expr.name == var) or \
              (isinstance(nxt, c_ast.Assignment) and nxt.op in ("+=", "-=")
               and isinstance(nxt.lvalue, c_ast.ID) and nxt.lvalue.name == var
               and var not in ids_in(nxt.rvalue))
    if not ok_next:
        return None
    bound = cond.right if isinstance(cond.left, c_ast.ID) and cond.left.name == var else cond.left
    if var in ids_in(bound):
        return None
    return var


class LoopAnalysis:
    """Decide whether one for loop can become `#pragma omp parallel for`."""

    def __init__(self, program: Program, fn: c_ast.FuncDef, loop: c_ast.For):
        self.program, self.fn, self.loop = program, fn, loop
        self.var = loop_variable(loop)
        self.reason: str | None = None
        self.plan: Plan | None = None
        if self.var is None:
            self.reason = "it is not a simple counting loop"
            return
        self._analyse()

    # -- collection --------------------------------------------------------
    def _collect(self):
        body = self.loop.stmt
        self.locals = {n.name for n in walk(body) if isinstance(n, c_ast.Decl) and n.name}
        self.writes: list[Write] = []
        self.reads: list[tuple[str, list, c_ast.Node]] = []   # (name, indices, node)
        self.read_ids: list[c_ast.ID] = []
        self.calls: list[str] = []
        self.blockers: list[str] = []
        self.has_while = False
        self.triangular = False
        write_targets = set()

        def note_write(target, op, node, stmt_line):
            root, indices = array_root(target)
            if isinstance(target, c_ast.ID):
                self.writes.append(Write(target.name, "scalar", op, node, [], stmt_line))
                write_targets.add(id(target))
            elif root is not None:
                self.writes.append(Write(root.name, "array", op, node, indices, stmt_line))
                write_targets.add(id(root))
            else:
                self.blockers.append(f"it writes through a pointer or struct ({to_c(target)})")

        def visit(node, stmt_line, depth_loops):
            line = node.coord.line if getattr(node, "coord", None) else stmt_line
            if isinstance(node, (c_ast.Return, c_ast.Goto)):
                self.blockers.append("it can leave the loop early (return or goto)")
            if isinstance(node, c_ast.Break) and depth_loops == 0:
                self.blockers.append("it can stop early with break")
            if isinstance(node, (c_ast.While, c_ast.DoWhile)):
                self.has_while = True
            if isinstance(node, c_ast.For) and node is not self.loop:
                if self.var in ids_in(node.init or c_ast.EmptyStatement()) | ids_in(node.cond or c_ast.EmptyStatement()):
                    self.triangular = True
            if isinstance(node, c_ast.FuncCall) and isinstance(node.name, c_ast.ID):
                name = node.name.name
                self.calls.append(name)
                if name in UNSAFE_CALLS:
                    self.blockers.append(f"it calls {name}(), which prints, reads input or uses shared random state")
                elif name in self.program.impure:
                    self.blockers.append(f"it calls {name}(), which changes global variables")
                if node.args:
                    for arg in node.args.exprs:
                        if isinstance(arg, c_ast.UnaryOp) and arg.op == "&":
                            root, _ = array_root(arg.expr)
                            target = arg.expr if isinstance(arg.expr, c_ast.ID) else root
                            if target is not None and target.name not in self.locals:
                                self.blockers.append(f"it passes the address of {target.name} to {name}()")
            if isinstance(node, c_ast.Assignment):
                note_write(node.lvalue, node.op, node, line)
            elif isinstance(node, c_ast.UnaryOp) and node.op in ("++", "--", "p++", "p--"):
                note_write(node.expr, node.op.replace("p", ""), node, line)
            loops = depth_loops + (1 if isinstance(node, (c_ast.For, c_ast.While, c_ast.DoWhile, c_ast.Switch)) else 0)
            for _, child in node.children():
                visit(child, line, loops)

        visit(body, self.loop.coord.line, 0)

        # Reads: every array access and ID that is not the target of a write.
        inner_refs = {id(n.name) for n in walk(body) if isinstance(n, c_ast.ArrayRef)
                      and isinstance(n.name, c_ast.ArrayRef)}
        for node in walk(body):
            if isinstance(node, c_ast.ArrayRef) and id(node) not in inner_refs:
                root, indices = array_root(node)
                if root is not None and id(root) not in write_targets:
                    self.reads.append((root.name, indices, node))
        self.read_ids = [n for n in walk(body) if isinstance(n, c_ast.ID) and id(n) not in write_targets]

        # Locals initialised once from an expression: used as aliases for index checks.
        assigned_later = {w.name for w in self.writes if w.kind == "scalar"}
        self.aliases = {}
        for n in walk(body):
            if isinstance(n, c_ast.Decl) and n.name and n.init is not None and n.name not in assigned_later \
                    and isinstance(n.init, c_ast.Node) and not isinstance(n.init, c_ast.InitList):
                self.aliases[n.name] = n.init

    # -- decisions ---------------------------------------------------------
    def _analyse(self):
        self._collect()
        if any(w.name == self.var for w in self.writes if w.kind == "scalar"):
            self.reason = f"the loop changes its own counter {self.var}"
            return
        if self.blockers:
            self.reason = self.blockers[0]
            return
        clauses, notes, atomics = [], [], []
        reductions: dict[str, list[str]] = {}
        private, lastprivate = [], []

        scalar_writes: dict[str, list[Write]] = {}
        array_writes: dict[str, list[Write]] = {}
        for w in self.writes:
            if w.name in self.locals or w.name == self.var:
                continue
            (scalar_writes if w.kind == "scalar" else array_writes).setdefault(w.name, []).append(w)

        overlap = set(scalar_writes) & set(array_writes)
        if overlap:
            name = sorted(overlap)[0]
            self.reason = f"{name} is both reassigned and indexed inside the loop"
            return

        for name, writes in scalar_writes.items():
            kind = self._scalar_kind(name, writes)
            if kind is None:
                self.reason = (f"{name} carries a value from one iteration to the next "
                               "(it is read before it is set, or updated in a way that is not a simple total)")
                return
            if kind in ("+", "*", "max", "min"):
                reductions.setdefault(kind, []).append(name)
            elif kind == "lastprivate":
                lastprivate.append(name)
            else:
                private.append(name)

        for name, writes in array_writes.items():
            decision = self._array_kind(name, writes)
            if decision is None:
                return
            if decision[0] == "reduction":
                reductions.setdefault("+", []).append(decision[1])
                notes.append(f"{name} is updated at positions that several iterations can share, so each "
                             f"thread adds into its own copy and OpenMP sums the copies at the end "
                             f"(an array reduction over {decision[1]}).")
            elif decision[0] == "atomic":
                atomics.extend(decision[1])
                notes.append(f"{name} is updated at positions that several iterations can share and its length "
                             "is not known, so each update is made atomic (one thread at a time).")

        schedule = "dynamic" if (self.has_while or self.triangular) else None
        for op, names in reductions.items():
            clauses.append(f"reduction({op}:{', '.join(names)})")
        if private:
            clauses.append(f"private({', '.join(private)})")
        if lastprivate:
            clauses.append(f"lastprivate({', '.join(lastprivate)})")
        if schedule:
            clauses.append(f"schedule({schedule})")
        self.plan = Plan(self.loop, self.var, clauses, schedule, sorted(set(atomics)), notes)
        self._explain(reductions, private, lastprivate, array_writes)

    def _scalar_kind(self, name: str, writes: list[Write]) -> str | None:
        """'+', '*', 'max', 'min' for reductions, 'private'/'lastprivate', or None if unsafe."""
        reads = [n for n in self.read_ids if n.name == name]
        ops = set()
        for w in writes:
            if w.op in ("++", "--"):
                ops.add("+")
            elif w.op in UPDATE_OPS and name not in ids_in(w.node.rvalue):
                ops.add(UPDATE_OPS[w.op])
            elif w.op == "=" and isinstance(w.node.rvalue, c_ast.BinaryOp) and w.node.rvalue.op in "+*" \
                    and isinstance(w.node.rvalue.left, c_ast.ID) and w.node.rvalue.left.name == name \
                    and name not in ids_in(w.node.rvalue.right):
                ops.add(w.node.rvalue.op)
            elif w.op == "=":
                extreme = self._extreme_pattern(name, w)
                ops.add(extreme or "=")
            else:
                ops.add("?")
        if len(ops) == 1 and ops <= {"+", "*"}:
            own_reads = sum(1 for w in writes if w.op == "=" for n in walk(w.node.rvalue)
                            if isinstance(n, c_ast.ID) and n.name == name)
            if len(reads) == own_reads:
                return ops.pop()
            return None
        if len(ops) == 1 and ops <= {"max", "min"}:
            # reads allowed only in the comparisons that guard the update
            allowed = sum(1 for w in writes for n in walk(self._guard_of(w).cond) if isinstance(n, c_ast.ID) and n.name == name)
            if len(reads) == allowed:
                return ops.pop()
            return None
        if ops == {"="}:
            first = self._first_reference(name)
            if first is not None and first in [w.node for w in writes] and self._is_top_level(first) \
                    and name not in ids_in(first.rvalue):
                used_after = any(isinstance(n, c_ast.ID) and n.name == name and n.coord
                                 and n.coord.line > last_line(self.loop) for n in walk(self.fn.body))
                return "lastprivate" if used_after else "private"
        return None

    def _guard_of(self, write: Write):
        for n in walk(self.loop.stmt):
            if isinstance(n, c_ast.If) and n.iffalse is None and any(m is write.node for m in walk(n.iftrue)):
                return n
        return None

    def _extreme_pattern(self, name: str, write: Write) -> str | None:
        guard = self._guard_of(write)
        if guard is None or not isinstance(guard.cond, c_ast.BinaryOp):
            return None
        stmts = guard.iftrue.block_items if isinstance(guard.iftrue, c_ast.Compound) else [guard.iftrue]
        if len(stmts or []) != 1 or stmts[0] is not write.node:
            return None
        cond, value = guard.cond, to_c(write.node.rvalue)
        left, right = to_c(cond.left), to_c(cond.right)
        if (cond.op in (">", ">=") and left == value and right == name) or \
                (cond.op in ("<", "<=") and left == name and right == value):
            return "max"
        if (cond.op in ("<", "<=") and left == value and right == name) or \
                (cond.op in (">", ">=") and left == name and right == value):
            return "min"
        return None

    def _first_reference(self, name: str):
        for n in walk(self.loop.stmt):
            if isinstance(n, c_ast.Assignment) and isinstance(n.lvalue, c_ast.ID) and n.lvalue.name == name:
                # the right-hand side is evaluated first
                if name in ids_in(n.rvalue):
                    return n.rvalue
                return n
            if isinstance(n, c_ast.ID) and n.name == name:
                return n
        return None

    def _is_top_level(self, node) -> bool:
        body = self.loop.stmt
        items = body.block_items if isinstance(body, c_ast.Compound) else [body]
        return any(item is node for item in items or [])

    def _array_kind(self, name: str, writes: list[Write]):
        indexed = [any(affine(ix, self.var, self.aliases) == "var" for ix in w.indices) for w in writes]
        if all(indexed):
            write_keys = {tuple(to_c(ix) for ix in w.indices) for w in writes}
            for rname, rindices, _ in self.reads:
                if rname == name and tuple(to_c(ix) for ix in rindices) not in write_keys:
                    self.reason = (f"{name} is written at one position and read at another in the same loop, "
                                   "so one iteration may need a value another iteration writes")
                    return None
            if any(n.name == name for n in self.read_ids
                   if not any(n is array_root(r[2])[0] for r in self.reads)):
                self.reason = f"{name} is used in a way the rules cannot follow"
                return None
            return ("shared",)
        if any(indexed):
            self.reason = f"{name} is written both at the loop's own position and at shared positions"
            return None
        if not all(w.op in ("+=", "-=", "++", "--") for w in writes):
            self.reason = (f"{name} is overwritten at positions that do not depend on {self.var}, "
                           "so iterations would overwrite each other")
            return None
        if any(r[0] == name for r in self.reads):
            self.reason = f"{name} is read while other iterations may be adding to it"
            return None
        length = self.program.array_length(self.fn, name)
        if length is not None:
            section = name if length == "" else f"{name}[:{length}]"
            return ("reduction", section)
        lines = [w.stmt_line for w in writes]
        return ("atomic", lines)

    def _explain(self, reductions, private, lastprivate, array_writes):
        notes = []
        own = [n for n, ws in array_writes.items() if self.plan and
               all(any(affine(ix, self.var, self.aliases) == "var" for ix in w.indices) for w in ws)]
        if own:
            notes.append(f"Each iteration of the {self.var} loop writes only its own entries of "
                         f"{', '.join(own)}, so the iterations are independent and can be shared out "
                         "between threads.")
        else:
            notes.append(f"The iterations of the {self.var} loop do not depend on each other, so they "
                         "can be shared out between threads.")
        for op, names in reductions.items():
            scalars = [n for n in names if "[" not in n and n not in array_writes]
            if not scalars:
                continue
            what = {"+": "a running total", "*": "a running product",
                    "max": "a running maximum", "min": "a running minimum"}[op]
            notes.append(f"{', '.join(scalars)} {'is' if len(scalars) == 1 else 'are'} {what}: each thread "
                         f"keeps its own partial value and OpenMP combines them at the end (reduction({op})).")
        if private:
            notes.append(f"{', '.join(private)} {'is' if len(private) == 1 else 'are'} set fresh in every "
                         "iteration, so each thread gets its own copy (private).")
        if lastprivate:
            notes.append(f"{', '.join(lastprivate)} is set fresh in every iteration and used after the loop, "
                         "so each thread gets its own copy and the last iteration's value is kept (lastprivate).")
        if self.plan.schedule:
            why = "an inner while loop runs a different number of times" if self.has_while else \
                "the inner loop's length depends on the row"
            notes.append(f"Iterations cost different amounts ({why}), so threads take rows as they "
                         "finish instead of fixed blocks (schedule(dynamic)).")
        notes.append("Variables declared inside the loop, and the loop counters, are already private to each thread.")
        self.plan.notes = notes + self.plan.notes


# --------------------------------------------------------------------------
# Choosing loops and writing the candidate
# --------------------------------------------------------------------------

def for_loops(fn: c_ast.FuncDef):
    """All for loops in a function with their nesting chain (outermost first)."""
    found = []

    def visit(node, chain):
        if isinstance(node, c_ast.For):
            chain = chain + [node]
            found.append((node, chain))
        for _, child in node.children():
            visit(child, chain)

    visit(fn.body, [])
    return found


def describe_loop(loop: c_ast.For, var: str | None) -> str:
    return f"line {loop.coord.line} (the {var} loop)" if var else f"line {loop.coord.line}"


def propose(source: str, profile: list[dict] | None = None, attempt: int = 1) -> dict:
    """Return a candidate in the same shape as the AI agent's."""
    ast = parse(source)
    program = Program(ast)
    lines = source.split("\n")

    loops = []          # (fn, loop, chain)
    for fn in program.functions.values():
        for loop, chain in for_loops(fn):
            loops.append((fn, loop, chain))
    cache: dict[int, LoopAnalysis] = {}

    def analysis(fn, loop):
        if id(loop) not in cache:
            cache[id(loop)] = LoopAnalysis(program, fn, loop)
        return cache[id(loop)]

    hot = [p for p in (profile or []) if float(p.get("percent", 0)) >= 2.0]
    hot.sort(key=lambda p: -float(p.get("percent", 0)))
    targets = []
    if hot:
        for p in hot:
            line = int(p["line"])
            chains = [(fn, chain) for fn, loop, chain in loops
                      if loop is chain[-1] and chain[0].coord.line <= line <= last_line(chain[0])
                      and loop.coord.line <= line <= last_line(loop)]
            if not chains:
                continue
            fn, chain = max(chains, key=lambda fc: len(fc[1]))  # the innermost enclosing loop's chain
            targets.append((fn, chain, line, float(p["percent"])))
    else:
        # No profile (the run was too short to sample): look at every outermost loop.
        for fn, loop, chain in loops:
            if len(chain) == 1:
                targets.append((fn, _chain_to_deepest(loops, loop), None, None))

    chosen: list[Plan] = []
    left_serial: list[str] = []
    seen_serial = set()
    for fn, chain, line, percent in targets:
        if any(plan.loop in chain for plan in chosen):
            continue
        safe = [l for l in chain if analysis(fn, l).plan is not None]
        for l in chain:
            a = analysis(fn, l)
            if a.plan is None and id(l) not in seen_serial and (not safe or chain.index(l) < chain.index(safe[0])):
                seen_serial.add(id(l))
                left_serial.append(f"{describe_loop(l, a.var)}: left serial because {a.reason}.")
        if not safe:
            continue
        pick = safe[min(attempt - 1, len(safe) - 1)]
        if any(_inside(pick, plan.loop) or _inside(plan.loop, pick) for plan in chosen):
            continue
        chosen.append(analysis(fn, pick).plan)

    if not chosen:
        raise RulesError("no loop near the hot lines passed the rules, so there is nothing safe to "
                         "parallelise automatically" + (": " + " ".join(left_serial) if left_serial else ""))

    insertions = []     # (line, text)
    changes = []
    for plan in chosen:
        for_line = plan.loop.coord.line
        text = lines[for_line - 1]
        if not text.lstrip().startswith("for"):
            continue
        indent = text[: len(text) - len(text.lstrip())]
        pragma = "#pragma omp parallel for" + (" " + " ".join(plan.clauses) if plan.clauses else "")
        insertions.append((for_line, indent + pragma))
        changes.append({"line": for_line, "code": pragma, "why": " ".join(plan.notes)})
        for at in plan.atomics:
            stmt = lines[at - 1]
            ind = stmt[: len(stmt) - len(stmt.lstrip())]
            insertions.append((at, ind + "#pragma omp atomic"))
            changes.append({"line": at, "code": "#pragma omp atomic",
                            "why": "This update can hit the same entry from two threads at once, so it is made atomic."})
    if not changes:
        raise RulesError("the chosen loops do not start on their own line, so the pragma cannot be placed safely")

    for at, text in sorted(insertions, key=lambda x: -x[0]):
        lines.insert(at - 1, text)
    changes.sort(key=lambda c: c["line"])
    n = len([c for c in changes if c["code"].startswith("#pragma omp parallel")])
    summary = (f"Rule-based mode (no AI model): parallelised {n} loop{'s' if n != 1 else ''} around the hottest "
               "lines using fixed rules for independent iterations, reductions and private variables. "
               "The verifier checks this code exactly as it checks AI-written code.")
    return {"parallel_source": "\n".join(lines), "changes": changes,
            "left_serial": left_serial, "summary": summary}


def _inside(inner: c_ast.For, outer: c_ast.For) -> bool:
    return inner is not outer and any(n is inner for n in walk(outer))


def _chain_to_deepest(loops, top):
    deepest = max((c for f, l, c in loops if c[0] is top), key=len)
    return deepest
