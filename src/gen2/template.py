"""Template DSL parser and evaluator: `{ent.field:mods}`, `[[decl ...]]`, `[[opt:...]]`, `[[if ...]]`, `[[alt]]`, `[[rep:...]]`, `[[scope:...]]`."""
from __future__ import annotations

import datetime
import re
from dataclasses import dataclass, field

from ..generator.names import inflect
from . import config as C
from . import lexdata as LX
from . import values as V
from .core import Ctx, Piece, TemplateError, _POSITIONS_OK
from .fields import field_pieces, parse_mods

_TOKEN_RE = re.compile(
    r"(\{\{|\}\}|\[\[(?:decl\s+[^\]]+|opt:[0-9.]+|/opt|if\s+[^\]]+|else|/if|alt|\||/alt|rep:[^\]]+|/rep|scope(?::[^\]]+)?|/scope)\]\]|\{[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)?(?::[^}]*)?\})"
)
_SLOT_RE = re.compile(r"^\{([A-Za-z_][A-Za-z0-9_]*)(?:\.([A-Za-z_][A-Za-z0-9_]*))?(?::([^}]*))?\}$")

_LAW_REFS = [
    "Azərbaycan Respublikası Əmək Məcəlləsinin 43-cü maddəsi",
    "Azərbaycan Respublikası Əmək Məcəlləsinin 74-cü maddəsi",
    "Azərbaycan Respublikası Mülki Məcəlləsinin 362.1-ci maddəsi",
    "Azərbaycan Respublikası Mülki Məcəlləsinin 700-cü maddəsi",
    "Azərbaycan Respublikası Vergi Məcəlləsinin 16.1-ci maddəsi",
    "Azərbaycan Respublikası İnzibati Xətalar Məcəlləsinin 192-ci maddəsi",
    "\"İcbari sığortalar haqqında\" Qanunun 52-ci maddəsi",
    "\"Banklar haqqında\" Qanunun 41-ci maddəsi",
]
_SCHEDULES = [
    "həftədə 5 gün, saat 09:00-dan 18:00-dək",
    "bazar ertəsi – cümə, saat 09:30–18:30",
    "növbəli iş rejimi (həftəlik 40 saat)",
]
_LOAN_PURPOSES = [
    "istehlak krediti",
    "təmir krediti",
    "təhsil krediti",
    "avtomobil krediti",
    "biznesin inkişafı krediti",
]
_CERT_PURPOSES = [
    "bank kreditinin rəsmiləşdirilməsi üçün",
    "tələb olunan quruma təqdim edilməsi üçün",
    "viza müraciətinə əlavə edilməsi üçün",
    "icarə müqaviləsinin bağlanması üçün",
]
_POA_SCOPES = [
    "bank hesabları üzrə əməliyyatların aparılması və çıxarışların alınması",
    "nəqliyyat vasitəsinin idarə edilməsi və texniki baxışdan keçirilməsi",
    "dövlət qurumlarında sənədlərin təqdim və qəbul edilməsi",
    "poçt bağlamalarının və rəsmi məktubların qəbul edilməsi",
]
_APP_SUBJECTS = [
    "əmək haqqı arayışının verilməsi",
    "kommunal ödənişlərin yenidən hesablanması",
    "məzuniyyət hüququnun rəsmiləşdirilməsi",
    "vergi borcu barədə sənədin təqdim edilməsi",
    "bank hesabının bağlanması",
]
_ITEMS = [
    "Ofis ləvazimatlarının təchizatı",
    "İKT avadanlıqlarına texniki xidmət",
    "Proqram təminatı lisenziyası",
    "Nəqliyyat və logistika xidməti",
    "Çap və poliqrafiya işləri",
    "Konsultasiya xidmətləri",
]


@dataclass(frozen=True)
class Template:
    id: str
    family: str
    split: str
    text: str
    layout: str = "formal"
    decl: dict = field(default_factory=dict)
    style: dict = field(default_factory=dict)
    pii_free: bool = False
    vars: dict = field(default_factory=dict)


@dataclass
class TextNode:
    text: str


@dataclass
class SlotNode:
    ent: str
    field: str | None
    mods: list[str]


@dataclass
class DeclNode:
    decls: dict[str, str]


@dataclass
class OptNode:
    prob: float
    body: list


@dataclass
class IfNode:
    cond: str
    then_body: list
    else_body: list


@dataclass
class AltNode:
    branches: list[list]


@dataclass
class RepNode:
    lo: int
    hi: int
    locals: tuple[str, ...]
    body: list


_PARSE_CACHE: dict[str, list] = {}


def parse_template(text: str) -> list:
    cached = _PARSE_CACHE.get(text)
    if cached is not None:
        return cached
    tokens = _TOKEN_RE.split(text)
    nodes, idx = _parse_block(tokens, 0, stop=set())
    if idx != len(tokens):
        raise TemplateError(f"unexpected trailing token at {idx}")
    _PARSE_CACHE[text] = nodes
    return nodes


def _parse_block(tokens: list[str], idx: int, stop: set[str]) -> tuple[list, int]:
    out: list = []
    n = len(tokens)
    while idx < n:
        tok = tokens[idx]
        if not tok:
            idx += 1
            continue
        if tok in stop:
            return out, idx
        if tok == "{{":
            out.append(TextNode("{"))
            idx += 1
        elif tok == "}}":
            out.append(TextNode("}"))
            idx += 1
        elif tok.startswith("[[decl "):
            body = tok[7:-2].strip()
            decls = {}
            for item in body.split():
                if "=" not in item:
                    raise TemplateError(f"bad decl item: {item!r}")
                k, v = item.split("=", 1)
                decls[k] = v
            out.append(DeclNode(decls))
            idx += 1
        elif tok.startswith("[[opt:"):
            prob = float(tok[6:-2])
            body, idx = _parse_block(tokens, idx + 1, {"[[/opt]]"})
            if idx >= n or tokens[idx] != "[[/opt]]":
                raise TemplateError("unclosed [[opt:...]]")
            out.append(OptNode(prob, body))
            idx += 1
        elif tok.startswith("[[if "):
            cond = tok[5:-2].strip()
            then_body, idx = _parse_block(tokens, idx + 1, {"[[else]]", "[[/if]]"})
            else_body: list = []
            if idx < n and tokens[idx] == "[[else]]":
                else_body, idx = _parse_block(tokens, idx + 1, {"[[/if]]"})
            if idx >= n or tokens[idx] != "[[/if]]":
                raise TemplateError(f"unclosed [[if {cond}]]")
            out.append(IfNode(cond, then_body, else_body))
            idx += 1
        elif tok == "[[alt]]":
            branches = []
            idx += 1
            while True:
                branch, idx = _parse_block(tokens, idx, {"[[|]]", "[[/alt]]"})
                branches.append(branch)
                if idx >= n:
                    raise TemplateError("unclosed [[alt]]")
                if tokens[idx] == "[[|]]":
                    idx += 1
                    continue
                break
            out.append(AltNode(branches))
            idx += 1
        elif tok.startswith("[[rep:") or tok.startswith("[[scope"):
            is_scope = tok.startswith("[[scope")
            if is_scope:
                inner = tok[7:-2].lstrip(":")
                lo, hi = 1, 1
                locs = tuple(x.strip() for x in inner.split(",") if x.strip()) if inner else ()
                end_tok = "[[/scope]]"
            else:
                spec = tok[6:-2]
                if ":" in spec:
                    cnt_s, loc_s = spec.split(":", 1)
                    locs = tuple(x.strip() for x in loc_s.split(",") if x.strip())
                else:
                    cnt_s, locs = spec, ()
                if ".." in cnt_s:
                    a, b = cnt_s.split("..", 1)
                    lo, hi = int(a), int(b)
                else:
                    lo = hi = int(cnt_s)
                end_tok = "[[/rep]]"
            body, idx = _parse_block(tokens, idx + 1, {end_tok})
            if idx >= n or tokens[idx] != end_tok:
                raise TemplateError(f"unclosed {tok}")
            out.append(RepNode(lo, hi, locs, body))
            idx += 1
        elif tok.startswith("[["):
            raise TemplateError(f"unexpected directive {tok!r}")
        elif tok.startswith("{") and tok.endswith("}"):
            m = _SLOT_RE.match(tok)
            if not m:
                raise TemplateError(f"invalid slot {tok!r}")
            ent, fld, mods = m.group(1), m.group(2), parse_mods(m.group(3))
            out.append(SlotNode(ent, fld, mods))
            idx += 1
        else:
            out.append(TextNode(tok))
            idx += 1
    if stop:
        raise TemplateError(f"missing closing tag from {sorted(stop)}")
    return out, idx


def _eval_cond(cond: str, ctx: Ctx) -> bool:
    cond = cond.strip()
    if " or " in cond:
        return any(_eval_cond(p, ctx) for p in cond.split(" or "))
    if " and " in cond:
        return all(_eval_cond(p, ctx) for p in cond.split(" and "))
    if cond.startswith("not "):
        return not _eval_cond(cond[4:], ctx)
    if cond.startswith("p:"):
        return ctx.rng.random() < float(cond[2:])
    if cond.startswith("rand < "):
        return ctx.rng.random() < float(cond[7:])
    if cond.startswith("has:") or cond.startswith("decl:"):
        name = cond.split(":", 1)[1].strip()
        return name in ctx.decl or name in ctx.entities
    for op in ("==", "!="):
        if op in cond:
            lhs, rhs = [x.strip() for x in cond.split(op, 1)]
            rhs_val = rhs.strip("'\"")
            if lhs == "split":
                val = ctx.split
            elif lhs == "rep_i":
                val = str(ctx.rep_i)
            elif "." in lhs:
                ename, attr = lhs.split(".", 1)
                ent = ctx.ent(ename)
                val = str(getattr(ent, attr))
            else:
                val = str(ctx.vars.get(lhs, ""))
            return (val == rhs_val) if op == "==" else (val != rhs_val)
    if cond.startswith("rep_i > "):
        return ctx.rep_i > int(cond[8:])
    return bool(ctx.vars.get(cond, False))


def _doc_cached(ctx: Ctx, key: str, fn):
    ck = (ctx.scope, key)
    if ck not in ctx._doc_cache:
        ctx._doc_cache[ck] = fn(ctx.r("doc", ctx.scope, key))
    return ctx._doc_cache[ck]


def doc_pieces(ctx: Ctx, field: str, mods: list[str]) -> list[Piece]:
    """Resolve non-PII document/distractor slots (`{doc.*}`). All carry label=None (O)."""
    if field == "rep_i":
        return [Piece(str(ctx.rep_i))]
    if field in ("date", "date1", "date2", "date_end", "expiry"):
        def _mk_date(r):
            base = V.rand_date(r, 2022, 2026)
            if field in ("date2", "date_end", "expiry"):
                d0 = _doc_cached(ctx, "date", lambda rr: V.rand_date(rr, 2022, 2026))
                return d0 + datetime.timedelta(days=r.randint(30, 1095))
            return base

        d = _doc_cached(ctx, field, _mk_date)
        valid = set(V.DATE_STYLES)
        st = next((m for m in mods if m in valid), None) or ctx.style_choice((ctx.scope, "doc_date"), V.DATE_STYLES, V.DATE_W)
        return [Piece(V.fmt_date(d, st), neg="date")]
    if field in ("contract", "order", "refnum", "case", "policy", "invoice", "protocol"):
        def _mk_num(r):
            y = r.randint(2023, 2026)
            n = r.randint(10, 9999)
            prefixes = {
                "contract": ["MQ-", "ƏM-", "KRD-", "İC-"],
                "order": ["K-", "ƏM-", "SR-", "KR-"],
                "refnum": ["AR-", "ÇX-", "QD-", "SN-"],
                "case": ["2-104/", "M-", "K-"],
                "policy": ["SĞ-", "POL-", "İS-"],
                "invoice": ["EQF-", "HF-", "QF-"],
                "protocol": ["PR-", "PT-", "YQ-"],
            }[field]
            p = r.choice(prefixes)
            return f"{p}{n}/{y % 100:02d}" if r.random() < 0.6 else f"{p}{n}/{y}"

        return [Piece(_doc_cached(ctx, field, _mk_num), neg="doc_num")]
    if field in ("money", "money2", "salary", "amount", "deposit", "premium"):
        def _mk_money(r):
            if field == "salary":
                amt = r.randrange(450, 4800, 50)
            elif field in ("deposit", "premium"):
                amt = r.randrange(150, 2500, 25)
            else:
                amt = r.choice([r.randint(45, 950), r.randrange(1000, 35000, 50)])
            cents = r.choice([0, 0, 0, 50, 25, 80])
            cur = r.choices(["AZN", "manat", "USD"], weights=[8, 2, 0.5])[0]
            s_amt = f"{amt:,}".replace(",", " ") if amt >= 1000 and r.random() < 0.6 else str(amt)
            if cents or r.random() < 0.4:
                sep = "," if r.random() < 0.7 else "."
                return f"{s_amt}{sep}{cents:02d} {cur}"
            return f"{s_amt} {cur}"

        return [Piece(_doc_cached(ctx, field, _mk_money), neg="money")]
    if field in ("percent", "rate"):
        val = _doc_cached(ctx, "percent", lambda r: f"{r.choice([6, 8, 10, 12, 14, 15, 18, 20, 24])}" + (f",{r.choice([5, 25, 75])}" if r.random() < 0.35 else "") + "%")
        return [Piece(val, neg="percent")]
    if field in ("term", "months"):
        val = _doc_cached(ctx, "term", lambda r: f"{r.choice([6, 12, 18, 24, 36, 48, 60])} ay")
        return [Piece(val)]
    if field in ("pos", "position"):
        val = _doc_cached(ctx, "pos", lambda r: r.choice(_POSITIONS_OK(ctx)))
        case = next((m for m in mods if m in C.CASES), "nom")
        if case != "nom":
            head, _, last = val.rpartition(" ")
            inf_last = inflect(last, case)
            val = (head + " " + inf_last) if head else inf_last
        return [Piece(val, neg="position")]
    if field == "dept":
        val = _doc_cached(ctx, "dept", lambda r: r.choice(LX.DEPARTMENTS))
        return [Piece(val, neg="dept")]
    if field == "law":
        val = _doc_cached(ctx, "law", lambda r: r.choice(_LAW_REFS))
        return [Piece(val, neg="law")]
    if field in ("qr", "vercode"):
        val = _doc_cached(ctx, "qr", lambda r: f"VRF-{V.digits(r, 4)}-{r.choice(['A7', 'B4', 'C9', 'D2'])}{V.digits(r, 2)}")
        return [Piece(val, neg="qr_code")]
    if field == "schedule":
        return [Piece(_doc_cached(ctx, "schedule", lambda r: r.choice(_SCHEDULES)))]
    if field == "loan_purpose":
        return [Piece(_doc_cached(ctx, "loan_purpose", lambda r: r.choice(_LOAN_PURPOSES)), neg="phrase")]
    if field == "cert_purpose":
        return [Piece(_doc_cached(ctx, "cert_purpose", lambda r: r.choice(_CERT_PURPOSES)), neg="phrase")]
    if field == "poa_scope":
        return [Piece(_doc_cached(ctx, "poa_scope", lambda r: r.choice(_POA_SCOPES)), neg="phrase")]
    if field == "app_subject":
        return [Piece(_doc_cached(ctx, "app_subject", lambda r: r.choice(_APP_SUBJECTS)), neg="phrase")]
    if field == "item":
        return [Piece(_doc_cached(ctx, "item", lambda r: r.choice(_ITEMS)), neg="phrase")]
    if field == "year":
        return [Piece(str(_doc_cached(ctx, "year", lambda r: r.randint(2023, 2026))))]
    raise TemplateError(f"unknown doc field {field!r}")


def eval_nodes(nodes: list, ctx: Ctx) -> list[Piece]:
    out: list[Piece] = []
    for node in nodes:
        if isinstance(node, TextNode):
            out.append(Piece(node.text))
        elif isinstance(node, DeclNode):
            ctx.decl.update(node.decls)
        elif isinstance(node, SlotNode):
            if node.ent == "rep_i" and node.field is None:
                out.append(Piece(str(ctx.rep_i)))
            elif node.ent == "doc":
                if not node.field:
                    raise TemplateError("doc slot requires field")
                out.extend(doc_pieces(ctx, node.field, node.mods))
            else:
                if not node.field:
                    raise TemplateError(f"slot {{{node.ent}}} requires field")
                ent = ctx.ent(node.ent)
                out.extend(field_pieces(ctx, ent, node.field, node.mods))
        elif isinstance(node, OptNode):
            if ctx.rng.random() < node.prob:
                out.extend(eval_nodes(node.body, ctx))
        elif isinstance(node, IfNode):
            branch = node.then_body if _eval_cond(node.cond, ctx) else node.else_body
            if branch:
                out.extend(eval_nodes(branch, ctx))
        elif isinstance(node, AltNode):
            branch = ctx.rng.choice(node.branches)
            out.extend(eval_nodes(branch, ctx))
        elif isinstance(node, RepNode):
            n_reps = node.lo if node.lo == node.hi else ctx.rng.randint(node.lo, node.hi)
            prev_scope = ctx.scope
            prev_rep = ctx.rep_i
            saved_ents = {k: ctx.entities.pop(k) for k in node.locals if k in ctx.entities}
            try:
                for i in range(1, n_reps + 1):
                    ctx._scope_seq += 1
                    ctx.scope = ctx._scope_seq
                    ctx.rep_i = i
                    for k in node.locals:
                        ctx.entities.pop(k, None)
                    out.extend(eval_nodes(node.body, ctx))
            finally:
                ctx.scope = prev_scope
                ctx.rep_i = prev_rep
                for k in node.locals:
                    ctx.entities.pop(k, None)
                ctx.entities.update(saved_ents)
        else:
            raise TemplateError(f"unknown AST node {type(node).__name__}")
    return out


def eval_template(tmpl: Template, ctx: Ctx) -> list[Piece]:
    if tmpl.decl:
        ctx.decl.update(tmpl.decl)
    if tmpl.vars:
        ctx.vars.update(tmpl.vars)
    nodes = parse_template(tmpl.text)
    return eval_nodes(nodes, ctx)
