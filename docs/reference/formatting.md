# Format specs

A format spec selects how a value renders. It is accepted by `__format__` — so by f-strings, `format()` and `str.format` — and by {func}`wadler_lindig_parts.pspec`.

For instructions, see {doc}`../how-to/format-quantities`. For the reasoning behind the design, see {doc}`../explanation/why-formatting-is-one-engine`.

```{code-block} python

>>> import unxt as u
>>> q = u.Q([1.0, 2, 3], "m")

```

## Grammar

```
spec := keyword ("-" keyword)* ["-" <python format spec>]
```

A spec is a `-`-joined run of keywords, optionally ending in a Python format spec that is applied to each element of the value.

The parse is left-to-right and total: tokens are consumed while they are keywords, and the first token that is not a keyword ends keyword parsing. Everything from that token onward, including any further `-`, is the Python format spec.

Consequence: **the format spec goes last.** `mul-name-.2f` is valid. `mul-.2f-name` sends `.2f-name` to the value axis, which rejects it as a malformed Python format spec.

An empty spec is `str(obj)`.

## Axes

Each keyword sets exactly one axis. Keywords are pairwise disjoint, so a run is order-independent: `html-bare` and `bare-html` are the same spec.

| Axis | Keywords | Default | Applies to | Renders as |
| --- | --- | --- | --- | --- |
| `layout` | `call`, `product` | `product` | both | `Quantity([1.], unit='m')` / `[1.] m` |
| `value` | `array`, `values`, `type`, or a Python format spec | `values` | both | `Array([1.], dtype=float32)` / `[1.]` / `f32[1]` |
| `markup` | `text`, `html`, `latex` | `text` | `product` | see [Markups](#markups) |
| `unit` | `symbol`, `name`, `dim` | `symbol` | both | `m` / `meter` / `length` |
| `sep` | `mul`, `bare` | `bare` | `product` | `1. * m` / `1. m` |
| `abbrev` | `abbrev` | off | `call` | `Q(...)` instead of `Quantity(...)` |
| `width` | `width=<n>` | 88 | both | line width the layout wraps at |
| `indent` | `indent=<n>` | 2 | both | indent of a wrapped layout |

Naming an axis the chosen layout does not have is an error, not a silent no-op: `call-mul` raises, because `call` layout has no separator.

```{code-block} python

>>> f"{q:type}"
'f32[3] m'
>>> f"{q:name}"
'[1., 2., 3.] meter'
>>> f"{q:call}"
"Quantity([1., 2., 3.], unit='m')"
>>> f"{q:mul}"
'[1., 2., 3.] * m'

```

An axis the layout _does_ have may still change nothing. `name` falls back to the symbol for a unit with no single long name, so a composite renders the same either way:

```{code-block} python

>>> f"{u.Q(1.0, 'km/s'):name}"
'1. km / s'

```

`width` and `indent` take a non-negative decimal integer. ASCII digits only; `width=１０` is not a count and falls through to the value axis.

```{code-block} python

>>> f"{q:call-width=20}"
"Quantity(\n  [1., 2., 3.],\n  unit='m'\n)"

>>> f"{q:call-indent=4-width=20}"
"Quantity(\n    [1., 2., 3.],\n    unit='m'\n)"

```

`width` applies in every markup. A markup's wrapper text is emitted but costs no columns, so HTML breaks at the same points plain text does.

```{code-block} python

>>> f"{q:width=10}"
'[1., 2.,\n   3.]\n  m'

>>> f"{q:html-width=10}"
'<span>[1., 2.,\n   3.]</span>\n  <span>m</span>'

```

## Aliases

An alias expands textually into keywords before parsing. It introduces no meaning the grammar does not already have, and combining one with a further keyword raises whatever its expansion would raise.

| Alias     | Expands to    |
| --------- | ------------- |
| `compact` | `call-abbrev` |
| `full`    | `call-array`  |
| `dims`    | `call-dim`    |

```{code-block} python

>>> f"{q:compact}"
"Q([1., 2., 3.], unit='m')"

>>> usys = u.unitsystem("kpc", "Myr", "Msun", "radian")
>>> f"{usys:dims}"
'LTMAUnitSystem(length, time, mass, angle)'

>>> f"{usys:.2f}"  # no values to format: same as the product layout
'unitsystem(kpc, Myr, solMass, rad)'

```

## Markups

| Markup  | Wraps output in | Element separator | Escaping                 |
| ------- | --------------- | ----------------- | ------------------------ |
| `text`  | nothing         | `, `              | none                     |
| `html`  | nothing         | `, `              | `html.escape`            |
| `latex` | `$…$`           | `,~`              | LaTeX special characters |

`latex` overrides the separator roles, because math mode discards literal whitespace: `bare` renders `\,` and `mul` renders `\;`. The row also overrides `gap` (`\ `) and `pm` (`\pm`); no `unxt` type emits those roles, and they are there for packages whose fragments do.

```{code-block} python

>>> f"{q:html}"
'<span>[1., 2., 3.]</span> <span>m</span>'
>>> f"{q:latex}"
'$[1.,~2.,~3.] \\, \\mathrm{m}$'

```

## Explicit axis assignment

Any keyword may be written as `axis=word`. This is the full form; a bare keyword is its shorthand.

```{code-block} python

>>> f"{q:unit=dim}"
'[1., 2., 3.] length'
>>> f"{q:markup=latex-sep=mul}" == f"{q:latex-mul}"
True

```

A bare word resolves while exactly one axis claims it. When two axes claim one word, the bare form raises and names both resolutions:

```
f"{q:dim}"  ->  ambiguous keyword 'dim'; claimed by 'manifold', 'unit'.
                Write it as one of: manifold=dim, unit=dim
```

Assignment is per token, so a collision costs one word: `latex-mul-unit=dim-.3f`.

`=` is also a fill character in a Python format spec, where it appears only at position 0 or 1. A spec such as `=>6` names no axis and falls through to the value axis.

```{code-block} python

>>> f"{u.Q(3, 'm'):=>6}"
'=====3 m'

```

## Registration

Axes, aliases and markups are the engine's extension points, and they belong to the engine: see [make a type formattable](https://galacticdynamics.github.io/wadler-lindig-parts/how-to/make-a-type-formattable/) for the guide, and {func}`wadler_lindig_parts.register_axis`, {func}`wadler_lindig_parts.register_alias` and {func}`wadler_lindig_parts.register_markup` for the signatures, the `Axis` fields and the collisions each refuses rather than overwriting.

Two consequences are worth stating here, where the tables above are. At most one axis may declare `free_text`, since a spec has exactly one trailing run; in `unxt` that axis is `value`, which is why the Python format spec goes last. And of everything tabulated on this page, `unxt` contributes only the `unit` and `abbrev` axes and the three aliases — the rest comes from the engine, and `coordinax` and `galax` add theirs as peers, not as extensions of `unxt`.

{class}`~wadler_lindig_parts.Spec`'s `of(**overrides)` builds a spec by hand, filling every registered axis from the registry. {func}`wadler_lindig_parts.inert_axes` returns the axes a spec set explicitly that changed nothing; it re-renders once per axis set, so it is a debugging call rather than something to run on every format.

## Errors

All of these raise `ValueError` from `__format__`.

| Condition | Example |
| --- | --- |
| unknown keyword, and not a valid Python format spec | `f"{q:nope}"` |
| one axis set twice | `f"{q:mul-bare}"`, `f"{q:type-.2f}"` |
| axis not applicable to the layout | `f"{q:call-mul}"` |
| ambiguous bare keyword | two axes claiming one word |
| unknown markup | `register_markup` not called for it |

Of `unxt`'s own types, a quantity formats its elements with a value format spec and a unit system ignores one. A type that registers no `pparts` follows the engine's defaults; see [how to make a type formattable](https://galacticdynamics.github.io/wadler-lindig-parts/how-to/make-a-type-formattable/) in the `wadler-lindig-parts` docs.
