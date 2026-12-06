# Accuracy: what each lane guarantees

This library evaluates the Boys function `F_n(x) = ∫₀¹ t^(2n) e^(−x t²) dt`, for orders n = 0 to 32
and arguments x ≥ 0.

It offers several lanes, which differ in precision and in cost. This page is the per-lane contract:
for each lane, the bound it guarantees and the arguments that bound covers, and where the lane stops
being usable; then what each axis inside a lane changes; then what the default selects when a call
names nothing; and, at the end, what is not claimed. The words it uses are defined on
[the API reference's landing page](mainpage.md) — *lane*, *region*, *route*, *scheme*, *partition*,
*band*, *cell* and *gate* among them. Four shorter pages sit beside this one:
`docs/getting-started.md` in this tree if you have not called the library yet,
[Choosing a lane](consumer-perspective.md) if you are deciding how much accuracy the calculation
needs, [Build facts](build-facts.md) for what a build of the library is, and
[Calling this library on a GPU](gpu-guide.md) if the lane you want is a device one — that page is
also where the device half's own bounds are read from, and says which of them a run stands behind.

**Read every figure with its instrument.** A *bound* is a ceiling a lane guarantees, and a *bar* is
the figure one row is judged against. A *measured* figure is what a program in this tree measured
against the committed reference; where it belongs to one machine, the machine is named beside it. A
figure counting instructions or retired slots is what the machine named beside it retired.

Every bound here is stated in the contract's own form. On the double lanes that form is the
**ladder-scaled** one, |computed − true| ≤ `1e-13 · F_0(x)` — the larger of `1e-13 · F_n(x)` and
`1e-13 · F_0(x)`, which is the `F_0(x)` arm at every cell — as the entry under *double* below and
[the specification's accuracy contract](specification.md#accuracy-contract) state. The other lanes
state a figure **relative to the value**, |computed − true| ≤ B · F_n(x), for every supported order
and argument, except where the lane's own entry adds a floor or states the figure as a term of the
result. Every one of these figures binds above the lane format's smallest normal (2^-1022 double,
2^-126 float), below which the return is subnormal or zero and no accuracy is claimed. A lane whose
figure is a term of the result rather than of the value says so in its own entry: the half lanes add
half of the returned value's last digit to a base, and the packed-half lane's bound is that digit
alone — neither of those two figures changed when the contract moved to the relative form. The
per-region budgets and the bars a fit is cut against stay **absolute** figures and are printed as
the measurements they are.

Every figure on this page is measured by a program in this tree, and the command below prints the
comparison for the machine you run it on — in a `<build>` configured with `-DBOYS_BUILD_TESTS=ON`,
because the gate is a target of the test suite and CMake caches what a directory was configured
with:

    cmake --build <build> --config Release --target boys-accuracy-gate
    <build>/Release/boys-accuracy-gate --strict      # the config directory is your generator's

It sweeps the documented entries over the committed reference grid and prints, lane by lane and
region by region, the worst error the lane delivered beside the bound claimed, ending in
`PASS: every claim this gate judges is met at this revision` (the rest of the line names the claim
rows judged, the registered claims and where documentation coverage is audited) or in the numbers of
the claims that did not hold and a non-zero status. `--per-order` extends it to every order and
`--probe n x` to a single cell.
`ctest` runs the same binary as one of its tests, but a passing `ctest` prints only how long the test
took.

**The lines before the tables are a record and not a failure.** The run prints five
`OVER (record, not judged)` lines first, at the smallest arguments. They are the slot of a
withdrawn reading of the header's table — that table read as a three-region one, a single region-A
cell of `1e-15` with no band row, so `1e-15` across the whole of x < x0 — kept and measured so the
reason it was withdrawn stays visible. The lane does not meet that reading anywhere in the band,
which is why the ratio on those lines is above one, and no verdict counts them: the marker says so
on each line, and the run's summary line counts them in none of its verdicts.

**A caller that has chosen a precision and does not want to choose an axis wants one name.** The
section *The default policy, per device, precision and shape class* states, for each class, what its
default selects, the bound it carries, and where those settings come from.

## How the argument affects the bound

The library evaluates the function differently at different argument sizes, and the error bound
differs with it:

| Arguments | Region | How they are evaluated |
|---|---|---|
| x < 11.899848152108484 | A | stored polynomial fits |
| 11.899848152108484 ≤ x < 28.98933773882074 | B | a stored fit at the lowest order, then upward recursion |
| x ≥ 28.98933773882074 | C | a closed-form asymptotic result |

Below about x = 1.0855 the lowest orders are inside their own fits. The argument at which an
order stops being read from its own fit rises with the order — 1.0855252345349333 for orders 0
to 4, 2.015297705335114 for 5 to 8, 4.897870299825657 for 9 to 16 and 10.783587858916762 for 17
to 32. Past its own boundary an order is served by recursion from a single fit, the band
seed, which is slightly less accurate than the fits themselves.

That single fit is the **extended band**: the part of region A running from the argument at which an
order stops being read from its own fit — the band's left edge is the lowest of them,
1.0855252345349333 — up to x = 11.899848152108484, where region B begins. It is its own fit at degree
24 in both routes, and it is why this page prints two bars for region A rather than one: the per-order
fits below an order's own end were cut against a 1e-15 bar, and the band above that end against
3e-14.

**Two lanes do not hold over the whole range**, and their entries say where they stop: the half
lanes return nothing usable once the result falls below their bound, and the packed-half lane covers
only the largest arguments.

## double

**At most 1e-13 of the value, or of the ladder's first rung where that is the wider.** One figure
over the whole of x ≥ 0: the error of a returned value is at or below the larger of `1e-13 · F_n(x)`
and `1e-13 · F_0(x)`, for both the single-argument and the batch form, above the smallest normal
double. Since F is decreasing in the order, the second arm is the wider one and the arm the bound
binds by wherever the order's own value is tiny. The figure was the absolute 5.5e-14 until this
release, and the number was too small where F is small and too large where F is large.

**That figure is the shipped build's.** It is a claim about the choices
[boys_build_defaults.hpp](../include/boys/boys_build_defaults.hpp) carries, and the accuracy gate is
what judges a default-configure build against it. A configure that points `BOYS_BUILD_DEFAULTS` at
another header builds a library whose unnamed calls resolve to that header's seven names instead —
the header the option probe's `--emit-defaults` writes, or any header satisfying the contract that
file states — and no figure on this page is a statement about such a build: nothing here certifies a
replaced build's delivered error. A replaced build's figures are the ones its own measurement
produced, and the option probe is the measurement this tree carries: it measures the build it is
compiled in, and its report prints each option's own numbers beside the reference it compared them
to. The accuracy gate marks the rows a replaced build cannot be judged against — the double lane's
published figure and the far-representation arms' figures — and prints their readings rather than a
verdict, and `boys-tests` takes the same reading of its far-representation bars.

The per-region budgets the fits were placed against are measurements, and they are absolute figures
on a different scale from the one above: 1e-15 over the per-order fits' own arguments, 3e-14 over
the extended band, 5.5e-14 for region C — that last one being the absolute figure the lane
states, and the figure its row still carries in `BoysLaneContracts()` below. Region B is the
exception: its seed is placed against the release contract itself, and its bar is 2.57e-14, the band
maximum of `1e-13 · F_0(x)` at x = 11.899848152108484, which is what `kRegionBFitBar` states. The
5e-14 absolute figure bounds no part of the region-B seed and is not
this tree's bar. The route table below prints each bar beside what its route delivers.

**The batch row is the lane's own figure and not a per-region reading of it**, and region A is where
that shows. A batch call answers every order to nmax at once, so no per-order figure bounds it:
orders at or past their own region-A end are read from the extended band in both lanes, and from
x = 1.0855252345349333 up every batch call's F_0 is the band's own value. So the band's own bar,
3e-14, is the tightest absolute figure this tree carries for that part of the column, and the stored
fits' 1e-15 bar bounds only the arguments below that edge, where the seed is a per-order fit read at
1e-15 under a reachable gain of at most 2.171050. Both entries carry the one relative figure, which
is the point of stating it that way.

`BoysLaneContracts()` — the list a program reads through `BoysAccuracyGuaranteed` — still returns
the absolute figures those rows were published with: 5.5e-14 for this lane, 1.5e-7 for the float
lane, the half figures unchanged. The list is re-made with the option probe's report rather than
with this page, and until it is, a caller asking the library for a double figure gets the older
form. Nothing else in the library answers with a bound.

**This is the most accurate double the library produces.** The stored coefficients are rounded to
double precision and hold only the sixteen or so significant digits a double can hold, so nothing
below about 1e-16 is reachable however the evaluation is arranged. The mathematics behind the fits is
more accurate than the numbers storing them, but by how much depends on the piece: against the
shipped coefficients the two are of the same order, the storage error usually a few times the
truncation and on some pieces smaller than it.

## The two fit routes

The double lane's fits come in two routes, chosen at the call site with `BoysAllOrdersWithRoute` and
reported by `BoysFitRoutes()`. A route is a way of serving a region, and the two
hold the same bar over the same interval.

The columns are: the route's name; the region the row serves; the left end of the interval its fit
covers; the argument its selector takes over at; the coefficients it stores; the error it was measured
to deliver against the committed reference; and the bar it is certified against.

| Route | Region | Fit covers | Selector serves from | Stored | Measured | Bar |
|---|---|---|---|---|---|---|
| chebyshev (default) | A | 0 | 0 | 1320 | 1.74e-16 | 3e-14 |
| rational minimax | A | 0 | 1.0855252345349333 | 891 | 2.46e-14 | 3e-14 |
| chebyshev (default) | B | 11.899848152108484 | 11.899848152108484 | 25 | 5.09e-17 | 2.57e-14 |
| rational minimax | B | 11.899848152108484 | 11.899848152108484 | 13 | 6.04e-15 | 2.57e-14 |

Region A's rows count the whole per-order table: one piece for each order over each of the region's
two bands, so 66 pieces, and "stored" is their coefficients summed. Region B's rows are the one seed
each route evaluates there, carried to higher orders by the region's own upward recursion.

**The bar column states two bases.** Region A's 3e-14 is the absolute budget the fits there were
placed against. Region B's 2.57e-14 is not an absolute budget: it is the band maximum of the
release's `1e-13 · F_0(x)` contract, reached at the region's left end x = 11.899848152108484. The
two figures are therefore not on one scale, and neither of them is the absolute 5e-14
the region-B rows are not judged at.

**The rational route in region A does not take over from zero, and it takes over per order.** Its
pieces span the same intervals as the Chebyshev ones, but the lane stops reading an order from that
order's own fit once the argument passes the order's own region-A end, and reaches it from the band
seed instead, where the lane's figure is the band's 3e-14 rather than the order's 1e-15. So the route
hands over each order at that order's own argument — 1.0855252345349333 for orders 0 to 4,
2.015297705335114 for 5 to 8, 4.897870299825657 for 9 to 16 and 10.783587858916762 for 17 to 32 — and
the row states the lowest of them, because that is the argument from which naming the route changes
any value. Below its own boundary an order keeps the default lane's value exactly, so the tighter
figure the lane documents there is untouched; above it the route holds the 3e-14 the lane documents
there rather than a bar of its own.

**The two region-A tables are not interchangeable, and their stored counts are not each other's
substitute.** The default table's pieces do a second job: the batch entry seeds its
downward recursion from the top order's piece over the whole of the region, and that recursion
carries the seed's error down to F_0 with a gain of max(1, b^n / ∏(j+½)) at the piece's right end b —
up to 1.04e5, at order 12 and the region's right end. The default pieces are fitted under a budget
divided by that gain, which is why the table stores more than the plain figure its row reports would
need, and why its 1320 is not what the same published bar would cost on its own. The rational pieces
are read one order at a time, are held to the published bar and nothing tighter, and a piece fitted
for the values alone does not survive that recursion: against the same reference and in the same
arithmetic the rational table's worst error after the gain is 6.01e-12, where the default table's is
1.04e-14, and 18 of the region's 66 rational pieces sit over the 2.5e-14 the shipped ones are fitted
under against none of the default pieces. **The rational route buys the interval's values, not a
seed.**

**The comparison is not "13 against 25" in region A.** Region B's two rows are two seeds for one
interval, so their stored counts sit directly against each other. In region A the rows count whole
tables — 1320 coefficients across the region's 66 pieces against 891 — and what the pair says is
that over the same intervals, against the same reference and in the same arithmetic, the default
route's table holds 1.74e-16 while spending 1320, and the rational route holds 2.46e-14 with 891. A reader
comparing the two counts is comparing a table fitted for the recursion's gain against one fitted for
the values alone, and the honest reading is the one the two rows state between them: both hold the
bar, and the rational route reaches it with fewer coefficients because it is asked for less.

**A rational fit costs one division per order**, where the split-Clenshaw Chebyshev form is
division-free. That is a real difference in the work, and which side of it a machine lands on is its
divide-to-multiply throughput — so no speed is claimed for either route here.

**The route is carried on every entry.** `BoysSingle`, `BoysAllOrders`, `BoysAllN` and `BoysFixedN`
all take the route the policy names, and each answers with the route's own fits rather than with the
shipped ones under its name: the two shapes that reach their values by a path of their own — the
plane entry's region-grouped path and the fixed-order entry's shaped path — are the shipped route's,
and a call naming the rational route is served by the per-argument body instead, which reads its fit
from the policy. The gate measures the carriage as a difference in the values rather than as a
sentence about the surface: naming the route changes what four entries return over the interval the
route's rows cover, and naming the default changes nothing.

**What the carriage delivers.** `BoysAllN` and `BoysFixedN` are swept over the whole committed grid,
every order, and judged against the named route's own bar for the region the argument falls in —
118,602 cells, worst delivered 2.21663e-14 at n = 2, x = 9.88955, no cell over. That bar is the
route's, not the entry's: the route's region-A row promises the region's 3e-14 bar, where the lane's
published figure is the larger of 1e-13 · F_n(x) and 1e-13 · F_0(x) — tighter than that bar wherever
F_0(x) is below 0.3, and looser above it — and the entry holds the route's bar over the region,
including the arguments below the
route's own selector where the shipped lane answers.

## Interval granularity: how narrowly the fitted domain is cut

A stored fit is a polynomial over one interval, and the interval's width is the lever on its degree:
the truncation bound carries the half-width as roughly `(h / 2d)^d`, so **halving a piece buys about
`2^d`**, while raising the degree at a fixed width buys far less, because the optimal ellipse
parameter falls as the degree rises and partly cancels the gain. **Splitting is the design move;
more degree is not.** The library offers three partitions and no spectrum between them. The narrow one
is the seam's default: `SeamPolicy<>` names the pieces cut to the proved bound, while a call site that
names no policy reads its class's row. `FitGranularity::kCoarsest` is how a caller asks for the
committed table by name. Beside those two,
`FitGranularity::kUniform` is a grid of one fixed width over the whole fitted domain, every order
fitted independently at one degree and no order built from another, chosen so that a call locates its
piece by a multiply rather than a search. All three cut one fit, so
the move is a choice of table and not of accuracy.

**What narrower pieces buy, and what they cost.** They cut the number of coefficients an evaluation
reads, not the size of the table: a narrower piece needs a lower degree, and there are more of them.
The choice is therefore between work per call and storage plus a piece lookup per call, and neither
partition is a coarser form of the other.

**The shipped partition's shape is the double lane's; the single-precision lane cuts the same
regions differently.** On the double lane, region A is two equal-width bands per order, at degree 20
and degree 18 — 40 stored coefficients per order, 1320 across the whole table — and region B is one
seed fit at degree 24, 25 stored. The single-precision lane's region A is per order again but two to
four pieces an order, all at degree 10 — 1408 stored across its table — and its region B is one seed
at degree 10, 11 stored. What the partition names is the structure the two lanes share: a per-order
piecewise region A and a single-seed region B. What it does not name is the piece count or the
degree, and those differ by lane.

The extended band is its own fit at degree 24 and is not a choice either member makes.
Read against the a-priori truncation bound below at the quantum-chemistry target of
1e-14, the double lane's region A holds 3.14e-18 and 2.58e-18 across its two bands, the
extended-band seed holds 5.98e-18, and the region-B seed holds 1.67e-17 over
`[11.899848152108484, 31)` — all far inside the target. The bound covers the region-B seed at this
revision: the degree-24 fit's proved truncation bound is 1.67e-17, and the gate's certified run
measures 5.09e-17 against the 2.57e-14 bar. The 1.36e-13 bound and the 9.92e-15 delivered figure
are a degree-18 seed's and belong to no row this tree carries.

**Region A's pieces are held to a second reading, and it is not the bound above.** A region-A piece
is read two ways. The single-order lane reads it at its own size, where region A is documented at
1e-15. The batch entry reads the top order's piece *and recurses downward from it to F_0*, so that
piece's error arrives at F_0 multiplied by

    w(n, b) = max(1, b^n / ∏(j + ½))

at the piece's right end `b`, the widest point of the gain. The shipped pieces were placed under that
reading already — the law the shipped fits are weighted by is `5e-14 / 2 / w(n, x)` — so the narrow
walk uses one criterion and not two average readings:

    budget(order, b) = min(1e-15, 2.5e-14 / w(n, b))

whose second term is the seed reading and whose minimum is the tighter of them. The gain binds only
above `w = 25`, which over region A is a trailing run of each order's pieces rather than the whole
region. Its size across the orders, at the region's right edge:

| order | `w(n, X0)` | order | `w(n, X0)` |
| --- | --- | --- | --- |
| 0 | 1 | 16 | 5.522e4 |
| 4 | 3056 | 20 | 1.063e4 |
| 8 | 5.078e4 | 24 | 914.6 |
| 12 | 1.04436e5 | 28 | 40.28 |
| | | 32 | 1 |

The envelope peaks at 1.04436e5, at order 12 and the region's right edge, and it tightens 127 of the
walk's 311 pieces — the trailing run of 27 of the 33 orders, from where the weight crosses 25 to the
piece that ends at the region's right edge. The tightest budget any piece is held to is 2.394e-19,
at order 12's last piece.

**The gain the walk holds is the envelope; the most a call reaches is 2.171050.** The
seeding fallback is taken only below the band's left edge, `x < 1.08552523453493330`, and what a call
pays there is its own top order's gain rather than the region's worst. For a fixed `x` the ratio
`x^n / ∏(j + ½)` rises with the order only until the order passes `x − ½` and falls after, so below
the band edge the largest value it has at an order of 3 or more is order 3's 0.682, and a call whose
top order is 3 or more seeds at gain 1. The two orders below that do amplify: 1.571153 when the top
order is 2, and 2.171050 when it is 1 — the latter only as `x` comes up to the band's edge, where it
is exactly `2x`. Against the envelope's 1.04436e5 that is a factor of 4.8e4.

Holding the envelope rather than the reachable figure is deliberate: a piece whose correctness
depended on which order an entry happened to seed from would be a fit that is sound only until the
dispatch changes, and the internal thresholds that choose the seed are not part of the contract. The
price it charges shows up as narrower pieces at the high orders' right ends rather than as accuracy.

**Where the bound comes from.** For F_n the analytic continuation carries an exact majorant:
`|F_n(z)| ≤ F_n(Re z)` by the triangle inequality applied to the integral representation, and F_n
decreases in its real argument. So on the Bernstein ellipse of `[a, b]` at parameter `rho` the
maximum modulus is at most `F_n(c − (h/2)(rho + 1/rho))` — the ellipse's leftmost point, with
`c = (a + b)/2` and `h = (b − a)/2`. Trefethen's interpolant bound ([Trefethen2019], ch. 8) then
gives

    E(n, a, b, d) = min over rho > 1 of 2 · F_n(c − (h/2)(rho + 1/rho)) · rho^(−d) / (rho − 1),

and **nothing in it samples the function**. The script that generates the tables computes it
(`tools/gen_boys_coefficients.py --derive-partition`), and the anchor that says the computation is
right is that it reproduces, to five significant figures, the two figures the same script's
constant table carries: 6.4676e-16 for F_0 on `[0, 5.94992407605424223]` at
degree 18, and 3.14e-18 at degree 20. Its series also agrees with the fit path's own stable series
to a worst relative difference of 2.4e-26.

**The derived narrower partition, region B.** Equalising the bound at 1e-14 and walking `[11.8998481521,
31)` left to right gives, per degree:

| degree per piece | pieces | stored in total | read per evaluation |
| --- | --- | --- | --- |
| 10 | 5 | 55 | 11 |
| 12 | 3 | 39 | 13 |
| 14 | 3 | 45 | 15 |
| 16 | 2 | 34 | 17 |
| 18 | 2 | 38 | 19 |
| 20 | 2 | 42 | 21 |
| 24 | 1 | 25 | 25 |

The narrow member is the first row: five pieces of width 2.86, 3.41, 4.09, 4.95 and 3.80, each
holding 1e-14 by the bound, **11 read against the shipped seed's 25** — the coefficient count an
evaluation reads falls by 14, and the table grows from 25 to 55. The last row is the shipped seed
itself, one fit over the whole interval, which is why the ladder's narrowest row costs what the
shipped seed costs in storage and in one evaluation's read.

**The derived narrower partition, region A.** Every order's interval is walked from zero to where
that order's last shipped piece ends — so the narrow member serves the whole of what it replaces and
nothing beyond it — at one degree, 10, under the budget above. The walk produces 311 pieces, 3421
stored coefficients, and its widths show both readings at work: F_0's pieces grow to 1.78 at the
widest, since the gain is 1 at order 0, while a high order's last pieces come back as narrow as
0.057 where the envelope binds. A piece is a cut of the region and not a property of a family, so the
rational route is fitted over these same pieces, and a piece the family's own degree pair could not
hold the target on is bisected: the result is 311 pieces again at 2611 stored coefficients, one
evaluation reading 6 to 9 of them where the Chebyshev fits on the same pieces read 11. The two
partitions as tables, the default route's counts beside them — the rows are the coefficients stored,
the stored rows (one piece is one row, and the seed is another), the degree a piece is fitted at, and
the coefficients one evaluation reads:

| | `FitGranularity::kCoarsest` | `FitGranularity::kNarrow` |
| --- | --- | --- |
| stored coefficients | 1345 (1320 region A + 25 region B) | 3476 (3421 + 55) |
| stored rows | 67 (66 pieces + 1 seed) | 316 (311 + 5) |
| degree | 20 and 18 in region A, 24 in region B | 10 everywhere |
| read per evaluation | 19 to 25 | 11 |

**The rational route's narrow table, and what it adds to those counts.** The route fitted over the
narrow cut stores 2650 coefficients in the same 316 rows — 2611 over region A and 39 over region B —
against the 891 its shipped region-A cover and its 13-coefficient shipped seed cost, and a region-A
evaluation reads 6 to 9 coefficients from a piece rather than the 11 the Chebyshev fits on the same
pieces read. Its region-A pieces are fitted to the target the shipped rational table was fitted to and
published at that route's 3e-14 bar, of which they deliver 2.42365e-14; its
region-B seed is published at the region's 2.57e-14 bar — the band maximum of the release's
`1e-13 · F_0(x)` contract — and delivers 1.39086e-14, and it is five pieces with
their own degree pairs rather than one numerator/denominator pair over the region, because it is the
narrow cut that makes a region-B seed of several pieces possible at all. Every one of those figures
is the worse of the two multiply-add routes, measured in the arithmetic the kernel runs on the
coefficients as they are stored, which is the criterion this lane's fits are accepted under and not
the exact reading the shipped tables were accepted on.

**What the member measures, and what the split does not buy.** Over region B the committed tables
are the first row of the degree ladder, and over the interval their pieces cover the gate's sweep
measures a worst error of 2.81428e-15 at n = 0, x = 11.9447. That is the reading a call gets; the
header's row for the same fits publishes 8.88178e-16, and the two figures do not agree. The shipped
seed's own row measures 2.21141e-16 at n = 0, x = 12.4643, so 2.81428e-15 / 2.21141e-16 = 12.7 is
how much *larger* the narrow member's error is here. **That difference is the derivation and not the
split**: the shipped seed is the degree-24 fit placed under the release contract itself, while the
narrow pieces are placed by the proved bound at 1e-14, and the conservative bound is what the
difference measures — it is conservative by a factor near 14 at this width (see the degree ladder
above), so the 1e-14 the pieces are solved for is not the 1e-14 they deliver. What the split buys is
holding that proved bound at *eleven* coefficients an evaluation rather than twenty-five. Over
region A the narrow pieces read 5.68258e-16 against the region's published 1e-15 bar, where the
shipped table reads 2.99763e-16 — both inside the bar, at 11 coefficients instead of 19 to 21, which
is what the region's redesign buys there. The gain the walk holds costs nothing measurable either:
the widest it gets on a call the dispatch can make is 2.171050, and both readings above stay inside
the region's bar.

**The trade, stated as a trade.** A consumer trades coefficients read per evaluation (19–25 → 11)
against table size (1345 → 3476) and a piece lookup per call. Nothing about it is a saving, and a
consumer whose cost is the table should not take it.

**Splitting the seed alone does not meet a 1e-14 target.** The degree has to follow the width, and
what decides is the proved bound rather than a coefficient count. At width 2.7285931 — the seed's own
19.10 divided by seven — a degree-6 fit of F_0 delivers a worst measured error of 1.05e-10 and its
a-priori bound is 1.76e-9, which is four to five orders worse than 1e-14. The degree that reaches the
target at that width is 10, at 11 stored. The bound is conservative rather than vacuous, and
consistently so. At degree 6 it is 1.75672e-9 against a measured 1.04996e-10, a ratio of 16.7; at
degree 8 it is 3.53129e-12 against 2.24464e-13, a ratio of 15.7; at degree 10 it is 6.27377e-15
against 4.54963e-16, a ratio of 13.8. **Seven stored is what a width-2.73 piece needs at a target
near 1e-10, not at 1e-14; the denominator there is 1.04996e-10 / 1.75672e-9 — the measured
truncation over the bound.**

**The option is exposed, certified, and refused only where a table or a kernel is still owed.**
`FitGranularity::kNarrow` is a field of `SeamPolicy` and a name the report can print. Its tables are
the generated header's, reachable through the same entries as the shipped partition. Its
certification is the accuracy gate's own block: one row per partition, scheme and call shape, each
judged against the bar the published table holds for the cell it ran in, with the worst cell named
on the row — and three more for the rational route
over the narrow partition. The call shapes are the stored fits read directly, the batch
entry below the band (where the seeding fallback is taken), the batch and plane entries over the band
and below, the batch entry over region B, the single-order entry at region A's cell, and the
single-order, fixed-order and plane entries over the whole grid. Four of the six Chebyshev rows move
between the partitions; the band-and-below row and the whole-grid row read the same figure under
either name. The first column is what the row measures, the two middle columns are the two
partitions, and the last is the bound the gate's row promises, stated in the basis its route uses:

| row, worst over both schemes | shipped | narrow | bar |
| --- | --- | --- | --- |
| batch entry, below band | 1.51607e-16 (n=0, x=1.07824) | 2.15136e-14 (n=32, x=1.05638) | contract: 1e-13 · F_n, 1e-13 · F_0 |
| stored seed, region B | 2.21141e-16 (n=0, x=12.4643) | 2.81428e-15 (n=0, x=11.9447) | contract: 1e-13 · F_n, 1e-13 · F_0 |
| batch entry, region B | 8.50281e-10 (n=32, x=11.8998) | 4.76515e-09 (n=32, x=11.8998) | contract: 1e-13 · F_n, 1e-13 · F_0 |
| stored fits and single entry, region A | 2.99763e-16 (n=0, x=5.7174) | 5.68258e-16 (n=0, x=9.14453) | contract: 1e-13 · F_n, 1e-13 · F_0 |
| batch and plane entry, band and below | 5.55227e-09 (n=32, x=10.7836) | 5.55227e-09 (n=32, x=10.7836) | contract: 1e-13 · F_n, 1e-13 · F_0 |
| single, fixed-order and plane entry, whole grid | 5.55227e-09 (n=32, x=10.7836) | 5.55227e-09 (n=32, x=10.7836) | per region (B_region) |
| rational route, region-A pieces | 2.46e-14 (shipped cover, published) | 2.21663e-14 (n=2, x=9.88955) | absolute: 3e-14 |
| rational route, region-B seed | 6.04e-15 (shipped seed) | 1.35447e-14 (n=0, x=14.9055) | absolute: 2.57e-14 (contract band max) |
| rational route, batch entry | — | 3.20701e-10 (n=5, x=10.2881) | contract: 1e-13 · F_n, 1e-13 · F_0 |

**The bar column is not one scale, and each row states the basis it was judged on.** The six
Chebyshev rows are judged against the release contract, and the cell prints its coefficient, `1e-13`:
at a cell the bound is the larger of `1e-13 · F_n(x)` and `1e-13 · F_0(x)`, and the delivered figure
is the gate's worst error over the value. The two are not on one scale. Where the F_0 arm binds the
bound relative to the value is `1e-13 · F_0 / F_n`, well above the printed coefficient; the batch
row's 5.55227e-09 is judged against that arm and reads 0.0962 of its bound. The
whole-grid row is the one the gate books as `per region (B_region)`, and region B's own bar there is
the 2.57e-14 band maximum. The rational route's two piece rows are absolute figures on the other
scale — 3e-14 for region A and 2.57e-14, the band maximum of the scaled contract, for the region-B
seed — and their delivered figures are absolute beside them, while its batch row is judged against
the contract again. Neither 3e-14 nor 2.57e-14 is the absolute 5e-14
the region-B rows are not judged at.

**The rows are met.** The last three rows are the rational route's own fits, judged against the
route's published bars rather than the Chebyshev rows' figures: the shipped cover of region A
delivers 2.46e-14 and the narrow pieces 2.21663e-14 against the route's absolute 3e-14 bar, the
shipped seed of region B delivers 6.04e-15 and the five narrow seed pieces 1.35447e-14 against the
region's 2.57e-14 band maximum, and the batch entry read through the narrow route lands at
3.20701e-10 at n = 5, x = 10.2881 against the contract's 1e-13. The block is counted apart from the
lane book and from the scheme rows, and those read what they read at that run's own revision: 32 of
32 claims and 29 of 29 scheme rows, whose combinations book read its own space with none refused —
**the space carries a third partition, and the book below is the current one**. What does move is
the option space, which reads 16 of 16 members supported, bounded and reachable: the piecewise
partitions are two of them, each measured over 413,260 cells at both schemes with 190,013 of them
reading differently under the other partition and none over the bar its row is judged at. The partition
book reports its carrying fraction, 681,370 of 899,566 axis cells (75.7%), as the cells able to
discriminate; the other 218,196 carry a bound at least as large as the value: a zero return, or complete
loss of the value, cannot exceed it; any larger error can. They are not counted in the rows above.

**What is carried, and what is still refused.** The narrow partition is a field of `SeamPolicy` and
a name the report prints, and every double-precision entry this library has reads it: the stored fits
directly, the batch entry's seeding fallback, the single-order entry, the plane entry, and the
across-orders packed lane. The rational route's own narrow pair tables, its across-orders packed
lane over the narrow pairs and the single-precision lanes' narrow tables are derived over those same
pieces the same way, so either route, under either scheme and on either packing axis, is a
call this build compiles rather than a table still owed. Nothing of the axis cross is refused: the
combinations book reads none refused, and the members it
counts apart are the device lane's — the ones the gate target that produced that run was not linked
against the device library for. That lane is carried in full: its narrow partition is cut and
uploaded beside the shipped one, its orders-axis entries are carried, and the routes and schemes of
both families are served on its arguments axis.
What no path here does is substitute: the two partitions are different fits of the same function over
the same interval, so a call answered from one under the other's name would return the shipped
numbers as narrow ones.
## float

**At most 2^-22 of the value everywhere, or 1.5e-7 where that is the larger, plus 1e-7 in the
plain-reciprocal form.** The value-proportional figure is this lane's own bar — 2^-22, about
2.38e-7 — and not the double lane's 1e-13 scaled down for the format. The lane's arithmetic is
binary32 and has an absolute floor, so the figure the lane publishes is the larger of its relative
arm and that floor: the 1.5e-7 absolute bound stays as the
floor under the relative one. A call answered by the plain reciprocal rather than by an exact
division adds 1e-7 to the error of the returned value, and the two forms are certified separately.

The batch entry computes a starting value in double precision and then
recurses in single.

**The limit is the number format.** A 32-bit float carries about seven significant digits, which is
about 6e-8 relative. The lane's relative arm is 4.0 times that digit (2^-22 / 6e-8), so the two are
within a factor of a few of each other: the arm is the format's own size and not a budget with room
in it. What the floor is for is small values: at F_n(x) = 1e-3 the relative arm is 2.4e-10, far
below the 1.5e-7 the lane can hold there, and the plain-reciprocal form adds its 1e-7 term to the
larger of the two.

**The single entry carries two fit routes, and both hold the bound above.** `BoysSingleF32WithRoute`
is `BoysSingleF32` with the fits that supply the lane's region-A seed and region-B seed selected
instead of fixed, and `BoysFitRoutesF32` reports them. The measured column is the gate's own sweep of
the committed reference, every order and every sample of the row's interval.

**The same two routes are open on the policy, and there the scheme comes with them.** The lane's
`BoysSingleF32`, `BoysAllOrdersF32`, `BoysFixedNF32`, `BoysAllNF32` and
`BoysAllNAtOrdersF32` take the `SeamPolicy` the double lane's entries take, so the route is a
template argument there as it is on `BoysSingleF32WithRoute`, and the scheme — the choice between the
Chebyshev
table and the monomial form of the same fits — is offered beside it. Every pair this lane stores is
carried, and the gate measures the single and all-orders entries with a policy, ten rows each, one
per policy for each region the policy's fits serve — the six the lane shipped, plus the narrow
partition's four. The lane's array entries carry the policy into those same two bodies, so those
rows are their readings at the same policy too: 294690 comparison cells with no
row measured over no argument, and no narrow row of them outside its bar in either multiply-add
route's build. The float lane's Horner reading is 7.68e-08 at its worst cell (order 0, x = 0.553691) over
region A and 2.22e-08 (order 32, x = 11.8998) over region B — absolute readings, like the table's,
carrying no comparison to the lane's published figure; the rational route's and the shipped route's
split Clenshaw figures are the table's above, unchanged.


| Route | Region | Interval | Stored | Measured (absolute) | Bar (absolute) |
|---|---|---|---|---|---|
| chebyshev (default) | A | 0 | 1408 | 1.24e-07 | 1.5e-07 |
| rational minimax | A | 0 | 465 | 1.44e-07 | 1.5e-07 |
| chebyshev (default) | B | 11.899848152108484 | 11 | 3.14e-08 | 1.5e-07 |
| rational minimax | B | 11.899848152108484 | 6 | 7.50e-08 | 1.5e-07 |

Both columns are absolute figures — what a fit of these coefficients was cut against and what it
delivered — and neither is the lane's published figure, which is 2^-22 of the value, or 1.5e-7 where that
is the larger. The two scales
are not a ratio of one another: a row's measured cell divided by its bar says nothing about what the
lane guarantees. The gate prints each row's published figure beside the worst it measures itself.

Each measured figure is the worse of the lane's two multiply-add routes: a build runs one of the
two, so a figure that covers one of them understates the other.

Region A's rows count the lane's whole per-order table over [0, 11.899848152108484), 97 pieces
against the rational route's 47, and both routes cover that interval from zero: this lane reads each
order from its own fit across the region, so it has no band boundary at which a selector would take
over, and the row does not name one.

**Both routes are open at the narrow partition as well**, which is a second cut of the same two
regions at degree 6: 218 pieces over region A and four over region B, with each route storing
its own fit on that cut. The Chebyshev route stores 1526 coefficients either way over region A
and 28 over region B, the rational route 1241 over region A and 18 over region B, and the gate's
single-entry policy rows measure them at 1.02681e-07 and 4.51733e-08 for the Chebyshev pair and
1.15993e-07 and 2.95023e-08 for the rational pair, over region A and region B respectively,
against the absolute 1.5e-07 bar those fits were cut against. Every narrow row is inside that bar on
the build the gate ran,
whose multiply-add route is the fused one. The figures the generated header publishes for
those fits are read the same way at each route: 1.19209e-07 over region A and 5.96046e-08 over
region B for the narrow Chebyshev pieces, both the same under either route, and 1.14376e-07
fused against 1.10598e-07 separate over region A and 3.29858e-08 under both over region B for
the rational ones. Region B's seed is where the narrowing costs rather than saves: 28 stored
against the shipped seed's 11 on the Chebyshev route, and 18 against 6 on the rational one, and
a call there reads 7 coefficients where the shipped seed reads 11.

**The stored counts are upper bounds, not minima.** Each count is the first the degree scan found
holding the target, not the family's minimum, so a cheaper cover may exist. **The two routes are a
trade and not a ranking**: region A stores 465 coefficients against 1408 and delivers 1.44e-07
against 1.24e-07, and region B stores 6 against 11 and delivers 7.50e-08 against 3.14e-08. Half the
coefficients at more error is worth having on a machine that pays for coefficient fetches and not on
one that does not, and no measurement here ranks the two.

## the region-A transform lane

A separate entry computes the fits of region A as a matrix product instead of by the fitted
recurrence: one product per band, all orders at once, for a batch of arguments. It is an alternative
to the lanes above and changes none of them. It adds nothing to them either, at the same precision:
its arithmetic mode is what the caller picks, and the mode decides both the bound and what hardware
can run it.

| Mode | Operand | Accumulated in | Bound over region A |
|---|---|---|---|
| fp64 | 64-bit | 64-bit | 1e-15 |
| 3xTF32 | 32-bit, as two 11-bit parts | 32-bit | 1e-15 + 2.5e-7 |
| bf16×6 | 32-bit, as three 8-bit parts | 32-bit | 1e-15 + 2.5e-7 |

The 64-bit mode's measured worst over region A is 2.21e-16, at n = 0, x = 0.0603: the fits'
own truncation, to which the product adds nothing of a different order. The other two deliver
1.92e-07 and 1.95e-07, which is their 32-bit accumulator's own floor.

**This lane's bounds stay absolute because the lane never sees a small value.** Over the whole of
the domain it serves, the smallest F it evaluates is 5.37e-3, so an absolute 1e-15 is at most 1e-15
/ 5.37e-3 = 1.86e-13 of the value there — looser than the 1e-13 the other lanes state, and therefore
a conservative way of saying the same thing. The two 32-bit rows are a floor of an accumulator and
not a fraction of a value, so they have no relative form to move to. This is a property of the
domain, not a licence for the other lanes: a lane that does see small values states its figure
relative to the value.

**The limit of the first is the table, and of the other two the accumulator.** Rounding an fp64
operand to 11-bit parts and summing six of them changes nothing while the total is 32-bit, so no
amount of operand precision reaches 64-bit-grade accuracy on a 32-bit accumulator. That is a
property of the card's accumulator, not of the split.

**The two 32-bit modes' bound is their accumulator's floor, not the fit's.** The stored fits are
accurate to far below that floor, so over the whole of region A their
bound is the floor itself. The 64-bit mode's floor is below the 1e-15 budget, so its bound is the same
1e-15 as the double lane's.

**The two 32-bit modes trade against the float lane rather than standing above it.** The floor they
deliver is 1.92e-7 absolute — the rows above state a 2.5e-7 bound, which is that floor with room —
and it does not follow the value. The float lane's figure is 2^-22 of the value, or 1.5e-7 where
that is the larger: 2.38e-7 at F = 1, and its floor below F ≈ 0.63. So a 32-bit transform result
is inside the float lane's figure above F ≈ 0.81 and outside it below — 1.92e-7 against that
1.5e-7 floor, a factor of 1.28, at the smallest value this lane's domain holds (5.37e-3). That is
the trade it offers: a float-lane-grade result from a card with no 64-bit arithmetic, whose error
is a floor rather than a fraction.

**These two bounds are arithmetic on a model, not a measurement of a card.** They were measured
against the committed reference grid and against a dense sweep of the band, but on a CPU that
emulates the mode's accumulator with ordinary 32-bit additions. A tensor core's fused sum does not
work that way: it truncates and aligns the terms with a limited number of extra bits, which makes it
less accurate than this model, never more. So the model can talk a caller out of a mode and cannot
talk one into it, and the 32-bit rows above are the ones it is least entitled to judge. The 64-bit
row is a claim about an ordinary double sum, a far narrower thing to assume, but it is still
untested on hardware. **No speed is claimed for any mode**: what was verified here is the
arithmetic.

**The domain is the whole of region A for the values themselves.** A caller who takes one order's
value as the starting point of the downward recursion is held to a tighter requirement, because
that recursion carries the order's error up to order 0 with a gain that peaks at 1.04e5 near the
band's right end and is 1 at the highest order. There the fp64 mode may seed at orders 0 to 2 and 25
to 32 and nowhere between — the admissible orders are not a range — and the two 32-bit modes may
seed at no order at all.

## half — storing 16-bit values and computing in 32-bit

**At most `1e-7` plus half of the last representable digit of the result.** This is the one bound
that mixes kinds: the second term is proportional to the size of the result — half of one of the
result's own last digits, which is what a relative bound is — and the first is the fp32 engine's
arithmetic cost stated absolutely, a floor that involves no value. It is left in that form: it is
already the value's own digit beside a floor, and the floor is why the lane claims nothing below a
certain size. The base is the figure the suite has always asserted; 5.4.0 publishes it, so the
sentence and the row are one figure rather than a published bar and a tighter internal one.

Half precision takes no part in the arithmetic. **The argument is rounded to 16 bits and the
evaluation runs at that rounded value**, so the bound compares the result against the function at the
rounded argument, not at the argument the caller passed. That distinction matters where the argument
is large: near x = 29 the rounding of the argument is coarser than the representation term in the
bound, so a caller who needs accuracy relative to their own argument should use the float or double
lane.

**The margin is thin, and it is not the same for both formats.** Both figures below were measured
against a 45-digit reference, over every argument either format can represent and every order: a
16-bit input is a finite set, so that sweep is exhaustive rather than dense, and it is the
instrument the two figures rest on. The fractions are of the published `1e-7` plus
half-ULP bound this lane states above, which is also the bar the suite asserts. A sparser grid
understates them — the
committed reference grid reads 0.999 of the slot for the 16-bit format and 0.9994 for the
brain-float one, and both figures here are worse. For the 16-bit format the worst case is
**0.9993 of the published bound**, a margin of 0.07 per cent. For the 16-bit brain-float format the worst
case is **0.99992 of the published bound**, a margin of 0.008 per cent, against the 16-bit format's 0.07. At
that distance the representation term is very nearly the whole bound, and the arithmetic term has
almost nothing left to spend. One extra step of error anywhere in the lane therefore pushes a
result over its bound. Treat this lane as inside its bound with nothing to spare.

**The sweep is the v5.1.1 record, and it is not a measurement of this release's default entry.**
The record is deposited under `tests/data/half-sweep`; it measured the scalar store-half entries,
`BoysSingleF16` and `BoysSingleBf16`, at tag `v5.1.1`. The default fp16 entry has changed since
that record, and no exhaustive rerun at this release is deposited: the ratios above are the
record's measurements of the entries it names, and the accuracy gate's committed grid is what
this release re-measures.

**The limit is the 16-bit format.** Sixteen bits carry
about eleven significant bits, or five parts in ten thousand, and the bound already spends half of
one such step on representing the result.

**Below a certain size the lane returns nothing usable.** The bound holds only where the result is
larger than `1e-7` plus half a representable digit. Smaller than that, the returned value becomes a
subnormal 16-bit number, and then exactly zero. **The bound is claimed over those larger arguments
and over no others.**

For 16-bit floats the point where the bound stops being useful is at arguments well inside the usable
range, and it moves with the order. Orders 3, 4 and 5 still return usable
values across the whole of the large-argument range; **the claim that every argument is past the
threshold holds from order 6 upward**. The
16-bit brain-float format has the same exponent range as a 32-bit float, so it keeps returning usable
values down to about 1e-38.

## packed half — the native lane

**Within 8 of the last representable digits of the returned value**, worst measured 4.243, for
arguments at or above x = 28.984375. The bound is stated in representable digits rather than as a
size, because that is the shape of this lane's error: a count of the value's own last digits is a
bound that follows the value down, so this lane already states the relative form and has no table,
no stored fit and no figure to move.

**It is not a drop-in for the half lane above.** It rounds once per calculation step, where that lane
rounds once per value, so it spends more of the result's precision than that lane's bound allows: the
worst cell this lane's own suite finds is 4.243 of those digits against the half-ULP the other lane
budgets, which is **8.5 times** its representation allowance. That is a floor set by having only
eleven significant bits, not by the algorithm. The steps that pay for it are the low orders, which
are the ones callers use most.

**The arithmetic is portable rather than hardware-backed.** Each step is evaluated in double
precision and rounded once to 16 bits, which gives the same correctly rounded result a native 16-bit
instruction would. This library carries no native 16-bit backend, so what the lane delivers is 16-bit
arithmetic's *results* rather than its *speed*. **No timing is claimed for it.**

**The limit is the exponent range, and the lane covers fewer orders than its argument bound
suggests.** The bound holds where the returned value is a normal 16-bit number, that is where the
result itself is at least 2^-29. The argument at which that stops depends steeply on the order:

| Orders | Arguments served, above x = 28.984375 |
|---|---|
| 0 and 1 | the whole 16-bit range, to 65504 |
| 2 | to about 2636 |
| 3 | to about 360 |
| 4 | to about 129 |
| 5 | to about 70 |
| 6 | to about 47 |
| 7 | to about 36 |
| 8 | to about 30 |
| **9 to 32** | **none** |

**Orders 9 and above have no argument at all at which this lane claims its bound**, because the
function is already below 2^-29 at the smallest argument the lane accepts. Twenty-four of the
thirty-three orders the library supports are in that position. A caller who needs those orders wants
the double or float lane.

Rescaling each order buys range and no accuracy. The rescaling is exact, so a rescaled lane returns
bit-identical results to an unscaled one. No rescaling reaches past that limit either, because the
range the recursion spans grows like x to the power n, against a fixed exponent range.

## The multiply-add route: fused or separate

The fits above are evaluated by a Chebyshev recurrence, and every step of that recurrence is one
multiply-add. A multiply-add can be delivered two ways, and they are not the same arithmetic:

- **fused** — the product is kept exact and the sum rounds once.
- **separate** — the product rounds to the format, and then the sum rounds again: two roundings.

**The two return different bits**, so which one a build runs is part of what every bound on this page
is a claim about. All of them are the fused route's.

**A target that has the fused instruction uses it.** There the fused step is one instruction and the
separate route is two, to a less accurate answer, so the fused route is the default and a caller
building for such a target need read no further.

**A target that does not have it pays a call.** Written as a fused multiply-add, the step compiles to
a call into the platform's math library. **That call is per multiply-add, not per value.** A fit of
degree d costs d + 1 steps, and this library's fits run

| Arguments | Steps per value |
|---|---|
| x < 1.0855252345349333 | 19 or 21, by order |
| 1.0855252345349333 ≤ x < 11.899848152108484 | 25 |
| 11.899848152108484 ≤ x < 28.98933773882074 | 25, once per value: the orders above 0 come from the upward recursion |
| x ≥ 28.98933773882074 | 0 |

for the double lane — the float lane's are 11 at every argument below 11.899848152108484 — so a
plain x86-64 build, which is MSVC's default with no `/arch` flag, pays that many library calls for
every value it evaluates. **No result changes; only the path to it.** A build with the fused
instruction pays nothing extra and is unaffected.

### the alternative, and its own measured bound

    cmake -S . -B build -DBOYS_MULADD_SEPARATE=ON

That build writes the multiply-add as a bare product-plus-add, which costs no call where there is no
fused instruction to call. **It is a different arithmetic and therefore a different error**, so the
figures below were measured at that route rather than carried over from the fused one. They are the
worst cell of each lane's sweep of the committed reference grid, against
the same independent reference the fused figures use.

**They were taken on MSVC x64 at its default architecture, Release, and they name that build.** A
target that contracts the bare form never reaches the separate route at all — the request is
answered with the fused arithmetic and the table below does not apply to it. On a target that does
not contract, the measured figures here are the ones the arithmetic gives, and a rebuild of this
library on another compiler is a second measurement rather than a confirmation of this one.

| lane | region | fused | separate | bound |
|---|---|---|---|---|
| double, single | x < 1.0855252345349333 | 2.22e-16 | 2.22e-16 | 1e-15 |
| double, single | 1.0855252345349333 ≤ x < 11.899848152108484 | 3.22e-15 | 4.63e-15 | 3e-14 |
| double, single | 11.899848152108484 ≤ x < 28.98933773882074 | 7.52e-16 | 7.52e-16 | 3e-14 |
| double, single | x ≥ 28.98933773882074 | 5e-14 | 5e-14 | 5.5e-14 |
| float, single | all arguments | 6.36e-08 | 7.49e-08 | 1.5e-07 |
| float, batch | all arguments | 1.08e-07 | 1.08e-07 | 1.5e-07 |

**No lane is held back on the fused route.** Every scalar lane holds the route's own bar at both
routes — the table's last column is the route's bar and not the lane's published figure, which is
stated in the lane's own section above — so the alternative is offered everywhere and no lane's figure
is withdrawn. The float single entry is the one that moves furthest, from 0.424 of its bound to 0.499:
a rise of 0.075 of a bound that is 1.5e-7 and nothing else, which leaves 0.501 of it in hand. The band
row is the other one that moves, from 0.107 of its bound to 0.154. The closest figure in this table is
region C's 0.909 of the route's 5.5e-14, which no route moves.

**Where a lane does not move, the reason differs.** Above x = 28.98933773882074 the closed form
reads no coefficient the route selects, and the one refinement its recurrence takes is written with
the fused operation by name, so no contraction route reaches it and both routes land on the same
bits. The float batch entry's worst cell is on the upward recursion, which is written as bare
multiplies, subtractions and one division that no multiply-add route governs. And the double lane's
worst cells at the smallest arguments and in the asymptotic region are not on a multiply-add either.

**Two lanes are outside the choice entirely.** The half lanes
evaluate in float and round to 16 bits once per value, so their multiply-adds are the float lane's —
but the 16-bit representation term dominates every cell they measure, and the route's difference is
orders below it, so the sweep finds the same worst cell on both routes. The packed-half
lane's chain is one multiply and one divide per order, so it takes no fused step either.

**The packed backends the report enumerates are inside the choice.** `avx2-fp64` and `avx2-fp32`
carry the route as a template parameter and are instantiated at the one the build selected, which is
what `BoysBackends()` reports for them: the fused route's step is one `vfmadd`, the separate route's
is a multiply and an add, and that second one is two roundings on every build because no compiler
flag reaches an instruction the source named. What they do not pay is the call a target without the
fused instruction charges the scalar lane for the same two roundings.

Which entries that reaches is narrower than the pair. The double backend is the one with a consumer
path: its region-A kernel is what `BoysAllN` runs on the arguments axis, and measured over that
region at `nmax = 4`, **879 of 2560** values of the lane move between the two routes, against **7 of
2560** before the route reached the kernel, while the kernel called directly on the same arguments
moves **11 of 40**. The seven are not the kernel — the direct call moves nothing at all before the
change — they sit where the lane's scalar tail is (`BoysSingle` at the end of the same body), and each
reads the scalar lane's bits exactly, so the lane was never purely one-rounding on a two-rounding
build.

The float backend is instantiated at the selected route and `BoysBackends()` reports it, but no entry
a consumer can call evaluates through it: the single-precision batch entry packs no arguments at all
(`BoysAllNF32` walks its arguments one at a time and hands each to the all-orders body, which runs the
across-orders lane), the half lane's own batch entry runs an f16-native ladder rather than this
backend, and the packed half kernels that do use it are called by this tree's tests and benchmarks
and by nothing else. So the route's float half is a report about an arithmetic the library compiles,
not a choice a caller can reach: what is missing is an entry a consumer can call that evaluates
through the float backend, which is a work item rather than a property of the axis.

The across-orders lane (`include/boys/boys_orders_lanes.hpp`) is a packed lane the route reaches: its
steps read the selection the build made, so its values move between the routes — **5,067 of 32,868**
values of the across-orders double lane and **3,723 of 32,868** of the float lane differ across the
two builds. At the fused route the lane's values are unchanged from before the route reached it: the
same hash over all 38,068 rows of the dump.

**The separate route does not remove every call, and the remainder is deliberate.** The transform
lane's own product contains no fused step at all — its splits are exact by construction and its
reduction is a plain add — but the recurrence that builds its basis matrix is a two-rounding
subtraction by contract, and the published figure for that lane is the one that recurrence is
evaluated at. One call per step of it remains. A build cannot have both those two roundings and no
call on a target with no fused instruction, and the contract is the part that does not move.
Separately, the report answers whether a bare product-plus-add contracts in a given build by
evaluating one — once per report, not per value. A caller who needs every call gone wants a target
that has the instruction.

### the same route, on a host that contracts

The fused column above is one measurement of one arithmetic, and it is not the whole of the fused
route. The bounds on this page are bounds on the arithmetic; the figure an arithmetic *delivers* is
a second thing, and the two come apart here because not every multiply-add in these fits is written
as a fused step. The recurrence bodies spell the step as a bare product-plus-add where that is what
they mean, and a compiler holding the contraction licence is free to fuse that form into one
rounding — which gcc and clang do by default wherever the target can form the instruction, and MSVC
does not under its default `/fp:precise`. So a build that
contracts evaluates **different arithmetic from one that does not**, on the same route, and a figure
measured on one is not a figure for the other.

**The architecture name does not decide this.** It is a property of the compiler and its flags, so it
is asked rather than assumed: the configure step evaluates a bare product-plus-add in the build and
compiles the claims against that answer, and `BoysBackends()` asks the same question again at run
time so a caller can attribute a value to the arithmetic that produced it (the section below prints
both lines). gcc and AppleClang contract one on arm64 and MSVC does not, on either architecture, so
the MSVC arm64 build delivers the x86-64 figures. Only part of the contract moves, and this is the
whole of it, against the same reference the table above uses:

| lane | region | contracted | not contracted | bound |
|---|---|---|---|---|
| double, single | x < 1.0855252345349333 | 2.22e-16 | 2.22e-16 | 1e-15 |
| double, single | 1.0855252345349333 ≤ x < 11.899848152108484 | 2.74e-15 | 3.22e-15 | 3e-14 |
| double, single | 11.899848152108484 ≤ x < 28.98933773882074 | 7.5e-16 | 7.52e-16 | 3e-14 |
| double, single | x ≥ 28.98933773882074 | 5e-14 | 5e-14 | 5.5e-14 |
| float, single | all arguments | 6.36e-08 | 6.36e-08 | 1.5e-07 |
| float, batch | all arguments | 9.11e-08 | 1.08e-07 | 1.5e-07 |

The double lane's first and fourth rows do not move at all: the same worst cell, to the digit, on
both arithmetics. Its third row keeps its worst cell, n = 32 at x = 11.8998, and reads 7.5e-16
contracted against 7.52e-16 not. What moves is its band between 1.0855 and 11.8998, whose worst cell
is n = 16 at x = 4.89985 without contraction and n = 8 at x = 2.05179 with it, and the float batch
lane with it, whose worst cell is n = 0 at x = 11.151 without contraction and n = 0 at x = 11.2499
with it. The float single lane is the one that does not move: n = 0 at x = 0.80868 either way, at
6.36e-08. The not-contracted column was measured on four configurations — MSVC on arm64, MSVC on
x86-64, clang on x86-64 and AppleClang on x86-64 — which agree to the digit, two architectures and
three compilers reaching one figure. The contracted column was measured on x86-64 by building with
`-mfma`, which is the flag that licenses the contraction there, and the figures under it are that
build's. That is the pair worth reading together, because it is what the licence turns on —
gcc and clang contract a bare product-plus-add when the target can form one, and only one of the two
architectures can without being told to.

The one configuration that contributes a measurement but no printed figures is gcc on arm64. It
reports `contract.this-tu.fp64=1` — it runs the contracted arithmetic — and its consumer check parts
company with the single lane over 10 of the same 9,240 comparisons, nine at the second element of a
strided call and one at the first, which is one of the two ways a contracting build has been seen to
take the licence. Its gate is green: `boys-accuracy-gate --strict` is a test in its ctest run and
passes there. What is missing is the printed figure alone — ctest shows a passing test's output only
under `-V`, and that leg does not carry the reading step the other five do — and the column it would
fill is the contracted one, which the two measurements above already give.

**Every bound on this page holds on both.** The contracted arithmetic's 2.74e-15 is 0.0915 of its 3e-14,
its float single row's 6.36e-08 is 0.424 of its 1.5e-07 and its float batch row's 9.11e-08 is 0.607 of
that same 1.5e-07, and no cell of any lane exceeded its bound on any of the
six configurations. Five of them print `32 of 32` documented claims met; on the sixth, gcc on arm64,
the gate is the `boys-accuracy-gate --strict` test in its ctest run, and that test passes. Its
consumer check prints 55 rule rows and every one reports zero cells above its bound. What a caller
reads — the bound — is the same on either arithmetic, which is why a row is judged against the same
figure either way and a caller who needs to know which arithmetic produced a value asks the report
rather than the architecture.

**The one claim that is not a bound moves with it.** `BoysFixedN` returns `BoysSingle`'s value at the
same order and argument, and the two run the same recurrence from the same source. Where the build
does not contract that source is one arithmetic and the two agree **bit for bit** — asserted, with no
tolerance, over 9,240 comparisons of the committed grid. Contracting does not license the same
arithmetic at two call sites, and a two-argument strided call is not the same generated code as a
one-argument call, so it permits the two to part company in the last place — though it does not
require it. On gcc, on arm64 and reproduced on x86-64 with `-mfma`, **10 of those 9,240 comparisons
differ**: nine at the second element of a strided call and one at the first. On clang with `-mfma` on
x86-64, and on AppleClang on arm64, which contract too, all 9,240 agree. The element-wise shape
agrees at all 8,712 of its comparisons on every one of those builds.

So the exactness is a property the arithmetic guarantees on one side of the licence and only permits
on the other, and the bound is what the entry promises either way. That is why the bound is asserted
on every build and the offsets are asserted where the arithmetic guarantees them, while the counts
are printed on all of them: the consumer entry reports how many comparisons it made and how many
agreed, so a host that takes the licence shows a figure rather than passing quietly, and no host is
asserted against an arithmetic the licence let it avoid.

### what a build reports

`BoysBackends()` prints the route beside the contraction measurement, so a caller can attribute a
value to the arithmetic that produced it without reading the source:

    muladd route : scalar-fp64 fused (bare product-plus-add does not contract here)
    muladd route : scalar-fp32 fused (bare product-plus-add does not contract here)

The second line is the measurement that decides the first. **A build that contracts a bare
product-plus-add reports the fused route even when the separate route was asked for**, because on
that build the bare form *is* the fused step and the two routes deliver the same bits; the separate
route is a name a report prints only where it is really two roundings.

### The evaluation scheme: split Clenshaw or Horner

A stored fit is a polynomial, and the recurrence above is one way to sum it. The single lanes offer a
second: the same fit, at the same degree over the same interval, evaluated by Horner's rule
on the monomial form of the same coefficients. **Both are offered and neither replaces the other.**
Horner's rule is the default: a call site that names no scheme is compiled as the entry naming
\c kHorner, and naming the split Clenshaw recurrence is how a caller asks for the other summation.
The two sum one fit to one bound, so the move is a choice of arithmetic and not of accuracy, and the
figures on this page are the fit's rather than either summation's.

The two schemes sum one polynomial at the full degree, so the stored fits' figures below are the
same reading twice and differ only by the arithmetic that carried the sum.

| scheme | stored fit | degree | stored | bound, fused route | bound, separate route |
| --- | --- | --- | --- | --- | --- |
| split Clenshaw | region A (per-order fits) | 20 | 21 | 4.441e-16 | 4.441e-16 |
| split Clenshaw | region B seed | 24 | 25 | 1.110e-16 | 1.110e-16 |
| split Clenshaw | extended band seed | 24 | 25 | 2.220e-16 | 2.220e-16 |
| Horner | region A (per-order fits) | 20 | 21 | 2.220e-16 | 4.441e-16 |
| Horner | region B seed | 24 | 25 | 1.110e-16 | 1.110e-16 |
| Horner | extended band seed | 24 | 25 | 2.220e-16 | 2.220e-16 |

Each bound is the worst error a sweep over the fit's own interval reached against the 60-digit
reference, rounded up to the next power of two so that it is a bound rather than the sweep's reading.
The monomial conversion is benign for the reason the fits are: the argument never leaves [−1, 1], so
the conversion's conditioning cannot grow.

**What the scheme reaches.** The double single lane: the per-order region-A fits,
the region-B seed and the extended-band seed. It reaches the float lane's single and batch entries as
well: those entries read the same pair of tables through their own
policy, and the float lane's Chebyshev fits are stored in both forms as the double lane's are.
**What it does not reach, and why.** Region C is evaluated by its closed form and stores no fit to
sum, so it is the same arithmetic under either scheme. The half lanes, the packed region-A lane and
the CUDA device lane are the split Clenshaw's and are not offered under the other scheme: the device
kernels carry the Chebyshev tables only, and the packed region-A lane's kernel is bypassed under
Horner, which costs the accelerated path and not the value. On the float lane the scheme reaches
the lane's own fits: the batch entry's region-A seed is the double lane's fit at the scheme the policy
names, and the single entry's fits and the batch entry's region-B seed are this lane's own, cut from
the monomial form when Horner is named.

`BoysEvalSchemes()` and `BoysEvalSchemeFits()` answer what exists and what each scheme promises on
each stored fit in the route in force, so a caller can ask without reading the kernel, and the
accuracy gate carries one measured row per scheme and stored fit beside its own rows.

**The scheme and the fit route compose.** A fit route names the fits that serve the regions and a
scheme names the summation a fit's coefficients are read in; a call site selects the pair with one
`SeamPolicy`, and every pair of the two enumerations is carried. The figures in this section are the
Chebyshev family's, at either scheme. A route whose own fit has one stored form — the rational
minimax family's monomial numerator and denominator — evaluates that fit the same way under either
scheme, and the scheme still reaches the parts of a call the route's own fits do not serve, which
are the shipped family's: a rational-route call at the Horner scheme is the rational fits over the
intervals their rows report and the Horner sums outside them. Every argument of a pair is therefore
covered by one of the two sections' measured rows — the route's row inside its served intervals, this
section's row outside — and no pair states a bound that neither row carries.

### The packing axis: which of a call's values share a vector

A packed lane keeps four doubles in a register, and a call has to supply four of something. The two
something this library has are the two axes a call shape has: four **arguments** at one order, and
four **orders** at one argument. Neither replaces the other — they evaluate the same stored fits by
the same arithmetic, and differ in which of a call's values the vector lanes hold.

The batch entry `BoysAllOrders(nmax, x, out)` computes every order at one argument, so an
across-arguments lane has one argument to put in its four lanes. The orders axis is the axis that
entry actually has: `nmax + 1` values wide, and every one of them is a stored fit of its own. Naming
it is a field of the policy every templated double-precision entry takes, `PackAxis::kOrders`, and
the values it returns are the per-order region-A fits read one order at a time rather than reached
from a seed by a recursion. `BoysPackAxes()` reports both members with the interval each one's
packed lane evaluates.

**Which entries carry it, and which call shapes cannot.** The axis needs four orders to fill a lane,
and this library has two call shapes that have them. `BoysAllOrders` is one. `BoysAllN` is the other:
its layout is `out[k * count + i] = F_k(x[i])`, so an argument's whole order vector is what the entry
writes, and the axis is the shape it already has. A plane call naming the axis takes the entry's
per-argument path — the all-orders entry's own body — and returns that entry's values under the axis
**bit for bit**, which the entry's suite asserts with no tolerance; what it gives up is the region
grouping, which exists to feed a lane that packs four *arguments* and has nothing to group when the
call has one argument to pack. The gate measures the axis on both shapes, and both rows read the same
figures because there is one arithmetic between them.

One call is refused where it is named, and it is measured by compiling the call in a configure probe
rather than by quoting an assertion. `BoysFixedN` produces exactly one order at every argument of an
array: a packed lane keeps four orders of one argument, the call has one, and no revision of that
entry produces four — the axis cannot be formed on it, which is a property of the call and not a table
nobody built.

The single-precision entries are refused for the opposite reason, and the two are not the same debt.
`BoysAllOrdersF32(nmax, x, out)` produces nmax + 1 orders of one argument, which is exactly what a
packed lane would hold, so the axis names real work on that shape; what the lane does not have is a
packed body — the AVX2 tier is double and half only — so a policy naming the axis there would be read
and then ignored, and the entry refuses it at the call site instead. `BoysSingleF32` answers one order
at one argument and has no lane to fill on either axis. The gate's refusal record separates the two
kinds and counts the first as outstanding work rather than as a limit of the call.

A route other than the shipped one was a limit of the other
kind — a table the lane did not carry — and it is built: the rational route's region-A fits cover the
same per-order intervals as the shipped piece table, so the lane reads them where it read that one.
The gate's packing book
measures both routes through both entries that carry the
axis, each against the figure that combination documents — and on the narrow
partition as well, on the shipped route.

**The narrow partition, where the axis had no kernel.** The lane's third limit looked structural and
was not. The shipped fetch steps from one order's coefficients to the next at a fixed stride, which
works because every order's piece in the shipped region-A table shares its interval and its degree
with the ones beside it; the narrow partition's pieces are cut per order, 311 pieces at 10 coefficients
each with their own intervals, so no such stride exists. A stride is one way to fill a register, not a
requirement of the axis: the lane fills it the other way, giving each of the four orders it holds
its own piece start and its own coefficients — one gather per stored coefficient rather than one
stride per group — and summing the four as one vector. The value the row promises is unchanged, and so
is the figure: the per-order bar is **|F̂ − F| ≤ 1e-15** on the per-order fits and **3e-14**
on the extended band that closes region A, the two cells the header's table keeps apart.

**Two lanes, two mappings, and the reference as the third party.** The narrow partition cannot carry
the bit-for-bit row above, and it is worth saying why rather than letting a reader find the gap. That
identity is between two lanes that map the argument the same way — `fma(x - a, 2/(b - a), -1)`. The
per-order narrow lane is the *scalar* entry, whose mapping is `2 (x - a) / (b - a) - 1`, and the two
roundings are not the same bits. So the narrow axis is measured as a difference in values from the
per-order narrow lane, and where the two part by more than 1e-15 the 80-digit reference says which
reading is the right one. Measured over the committed reference grid's 21,285 region-A cells:

| quantity | split Clenshaw | Horner |
| --- | --- | --- |
| axis, worst against the reference | 2.22e-16 | 2.22e-16 |
| per-order narrow lane, worst against the reference | 3.22e-15 | 3.22e-15 |
| cells where the two lanes part by more than 1e-15 | 32 | 30 |
| ... of those, the reference is on the axis's side | 32 | 30 |
| ... of those, the axis is inside its 1e-15 | 32 | 30 |
| ... of those, the per-order lane is outside its own figure | 0 | 0 |

Every parting cell sits in the extended band, where the single lane's own figure is 3e-14 and not
1e-15, and the per-order lane is inside that figure at all of them: the two are held to different
budgets because they are different lanes. The worst of the parting cells, at n = 16 and
x = 4.8998472055064735, has the axis **5.82e-17** from the reference and the per-order lane
**3.22e-15**, and the same reference the axis is measured against is the one this page measures every
other region-A row at.

**The domain is region A, and its bounds are the fits' own.** The orders lane covers `0 <= x < kX0`
— `kX0` is the library's constant for 11.899848152108484, the argument at which region A ends — and
is certified against the per-order region-A bar by cell, **|F̂ − F| ≤ 1e-15** on the per-order
fits and **3e-14** on the extended band. At the certified split
Clenshaw scheme its values are the across-arguments lane's values **bit for bit** — one exact
comparison over 3,009 arguments and every order, 99,297 of 99,297 values, with no tolerance, because
a reordered step or a coefficient read one index out would still return a plausible number. That
comparison is the fused route's: on a separate-route build the two are two arithmetics, and both lanes
carry the route the build selected while still spelling their steps apart.
There **93,934 of 99,297** values are bit-identical and the two part by at most **2.220e-16**,
inside the region's 1e-15, and the lane's own test carries both legs. That row
is the shipped partition's, for the reason in the paragraph above; on the narrow partition the same
question is answered by the reference table instead. Past
`kX0` the entry runs the certified scalar single lane one order at a time, so it is defined for
every argument the library accepts; that path is bit-identical to `BoysSingle`, and the gate measures
it over the whole reference grid rather than assuming it.

**The fetch decides the ranking, and the counter decides the fetch.** Two coefficient fetches
compute the same lane: one AVX2 gather, and four scalar loads joined by `_mm256_set_pd`. The two are
**bit-identical over every scheme and every value** — the lane's own test asserts it — so this is a
choice of instruction and of nothing else. Measured on one machine (Intel Core i7-9850H, Linux perf
under WSL2, `instructions:u` and `uops_retired.retire_slots:u`), 2,048,000 calls of
`BoysAllOrders(32, x, out)` over 1,024 log-uniform arguments in [1e-3, kX0) at 2,000 repetitions,
67,584,000 output values:

| route | instructions | retired slots | slots per call | slots per value |
| --- | --- | --- | --- | --- |
| shipped `BoysAllOrders` (a seed and a recursion) | 6,326,028,230 | 6,687,926,524 | 3,265.6 | 98.96 |
| orders axis, composed fetch | 5,072,522,334 | **4,719,806,211** | 2,304.6 | 69.84 |
| orders axis, gathered fetch | **4,154,092,317** | 9,550,724,437 | 4,662.9 | 141.33 |
| across-arguments lane forced onto this shape | 30,369,673,181 | 27,806,856,380 | 13,577.6 | 411.38 |

**The composed row is one of two measurements of that variant, and the older one.** Re-measured over
the same calls and the same shape, the composed variant retires **6,570,938,098** instructions and
**6,845,085,236** slots, in three runs agreeing to within 232 instructions and 0.02% of slots, where
the row above says 5,072,522,334 and 4,719,806,211; the row was taken against an earlier generation
of the tables, and the **1.42** and **2.02** ratios this page draws from it are the ones that move
with it. The gathered row reproduces to within a percent (4,115,182,612 / 9,510,675,358) and so does
the shipped entry's (6,326,030,697 / 6,729,655,927, the instruction count to seven digits of the
published figure). Both pairs are reported rather than one, because restating the row would hide the
distance a reader measuring the same variant would find.

Read the two columns against each other. **The gathered variant retires the fewest instructions of
any lane here and the most slots of any lane here**: it is the fastest by instruction count and the
slowest by retired slots, and the shipped route sits between it and the composed one on both. The
same code, the same values, the same accuracy — and the ranking inverts with the counter. Retired
slots is the counter that decides, because a gather on this part of this microarchitecture is a
microcode assist rather than a single retirement, and the composed form is what ships because of it.

**The measured advantages, in the counter that decides.** The orders axis at the composed fetch
retires **4,719,806,211** slots against the shipped entry's **6,687,926,524**, which is a ratio of
**1.42**; against the across-arguments lane's **27,806,856,380** it is a ratio of **5.89**. Both are
a function of the workload's size and are quoted with it: the same pair measured over 64 arguments
per call gives 297,004,529 against 430,755,616, a ratio of 1.45, and over 4,096 it gives
18,872,789,147 against 26,699,353,538, a ratio of 1.41.

**Why, in the same units.** The composed fetch retires **4,719,806,211** slots where the gathered one
retires **9,550,724,437**, a ratio of **2.02**, so the gather costs 2,358 more retired slots per call
over the 2,048,000 calls measured. A call evaluates its 33 orders as 8 vector groups and one scalar
tail, and each group performs one fetch per stored coefficient — 21 at the first band's degree 20 —
which is 169 fetches a call here. So the gather's own excess is 2,358 / 169 = **13.95 retired slots
per fetch**, which is the mechanism rather than the whole figure.

**The narrow partition's lane, in the same units.** The narrow partition's orders axis is measured
against the loop of four scalar evaluations it replaces — what the axis would otherwise be at that
partition — over the same call, the same machine and the same counter pair. One variant per process,
so no pair is subtracted across runs:

| variant | instructions | retired slots | slots per call | slots per value |
| --- | --- | --- | --- | --- |
| narrow partition, orders axis, split Clenshaw | 6,061,196,228 | 8,887,109,142 | 4,339.4 | 131.50 |
| the four scalar orders it replaces, same scheme | 19,665,326,588 | 21,004,501,686 | 10,256.1 | 310.79 |
| narrow partition, orders axis, Horner | 5,149,807,654 | 7,963,896,750 | 3,888.6 | 117.84 |
| the four scalar orders it replaces, same scheme | 14,361,758,765 | 15,037,495,121 | 7,342.5 | 222.50 |

The packed lane retires **2.36×** fewer slots and **3.24×** fewer instructions than the loop at split
Clenshaw, and **1.89×** and **2.79×** at Horner: in the run above the gathered fetch is cheaper than
the four scalar calls it replaces, so the price the gather pays against the composed fetch above is
still a price paid against a loop that pays more. It is a vector path by source and not by count
alone — four orders in one `__m256d`, the group's four piece offsets in one `__m128i`, and one
`_mm256_i32gather_pd` per stored coefficient index, or `deg + 1` a group, where `deg` is the largest
of the group's four certified degrees. A call evaluates its 33 orders as 8 vector groups and one
scalar tail, so at the stored degree 10 it performs 11 gathers a group and **88 a call**, against the
shipped partition's 169 — and it retires 623,566,216 fewer slots over the same 2,048,000 calls while
also paying a per-lane piece scan and mapping the shipped lane does not, so those 81 gathers a call
are worth **at least 3.76 slots each**, the lane's extra geometry already inside that difference.

What the two lanes cannot be compared on is identity: the narrow axis reads its fits under the
shipped lane's `fma` mapping and the per-order narrow lane under `2 (x - a) / (b - a) - 1`, so the
narrow axis is held to the reference above instead of to a bit-for-bit row, for the mapping reason
given with it.

**The re-measurement obligation.** A second packed path is re-measured whenever another axis moves,
because every figure above is a property of one build's code and one machine's microarchitecture — a
µop count is a fact about the CPU it was taken on, and nothing here generalises to another. This
section states one machine, one counter pair and one call shape, and no time: a time taken on a
loaded machine is not a measurement, and the two counters are. The route's own benchmark driver
(`benchmarks/boys_across_orders_benchmark.cpp`, `BUILD_BENCHMARKS=ON`) prints the work it did and the
worst deviation from the shipped entry beside each run, so a count can never be of a broken variant,
and its header carries the exact command that reproduces the two columns.

**What the lane reads.** The lane evaluates the stored fit the policy names: the shipped Chebyshev
piece table on the shipped route, and the rational route's region-A pairs where that route is named —
their pieces cover the same per-order intervals. `BoysFixedN` has one order to fill a vector lane with, so the
orders axis cannot be formed on it at all — that is the entry's signature and not a body nobody
built. Each limit names the combination and what is not certified about it; none falls back silently
to another axis.

### The same axis on the single-precision engines: eight orders to a register

The double lane's width is set by its arithmetic path — `avx2-fp64`, four doubles to a `__m256` — and
the single-precision path `avx2-fp32` holds eight floats in the same register, so the float lane's
orders axis is **eight wide**. The width is not the interesting difference. The tables are.

**One premise the double lane rests on is false here.** Every one of the double lane's region-A fits
is cut at the same boundaries to the same degree, so one argument selects one piece index, one mapped
argument and one coefficient stride for the whole vector. The float table gives each order its own
cover: order 0 is cut into two pieces and order 14 into three, and a break is not shared between
orders. A fixed argument therefore selects a *different* piece in each of the eight lanes, and the
offset from one lane's coefficients to the next is not a stride at all. The float lane's vector
carries the per-lane geometry instead — one mapped argument and one coefficient base per lane — and
for the same reason it needs no uniform-piece premise to test before it runs.

**What the eight lanes do share is the degree**, because the split Clenshaw's even/odd structure
belongs to the degree and not to a coefficient. The group runs at its lanes' largest degree, and a
lane whose own fit is cut shorter reads zeros above its own cut. That is not an approximation of the
lane's polynomial; it *is* the lane's polynomial, and down the recurrence it is the lane's own
arithmetic: the extra top step has an exact zero for both of its terms, so it hands the lane the
state its own-degree summation would have started from. The claim is therefore the strong one — the
packed value is the per-order value — and it is asserted as bit-identity rather than as a tolerance,
on the same reasoning the double lane's is.

**The route is not what separates the two lanes: both run the one the build selected.** The two
packed backends are templates over the route, defaulted to that selection
(`include/boys/boys_backend_simd.hpp`, `Avx2Fp64` and `Avx2Fp32`), and the across-orders lane's own
steps read the same selection, so a build with `BOYS_MULADD_SEPARATE=ON` hands the packed lane the
two-rounding form on the same terms as the scalar lane. The packed backends spell that multiply-add
themselves from the selection rather than leaving the step to the compiler, so the arithmetic is the
one the build named. The two lanes are
therefore one arithmetic on both builds, and on either build the packed lane's values are the same
bits as the per-order lane's: **0 of 879,351** swept values differ and the worst parting is
0.000e+00, on the two-rounding build as on the fused one.

Those 879,351 values are this tree's own sweeps, every one of them run by
`tests/boys_orders_f32_test.cpp` on whichever build it is compiled into: 199,815 values from five
policies — chebyshev and rational minimax, each under split Clenshaw and Horner, and the fp16
budget's chebyshev split — over the 1,211 arguments of the lane's region-A grid and every order 0 to
32; 679,371 values from every `nmax` in that range over the same arguments; and 165 values from five
arguments past the lane's own interval. The counts and the zeros are the same on both builds. The
assertion that reads the count is made where the build is fused; where it is two-rounding the test
prints the same count and is compiled not to assert it (`tests/boys_orders_f32_test.cpp`, the
`kScalarIsFused()` guard).

What does move between the builds is the distance from the double lane, and it stays inside the bar:

| policy | packed, from the double lane, fused build | packed, from the double lane, two-rounding build | packed versus per-order | bar |
| --- | --- | --- | --- | --- |
| chebyshev, split Clenshaw | 1.069e-07 | 1.069e-07 | 0 of 39,963 | 1.5e-07 |
| chebyshev, Horner | 6.988e-08 | 7.886e-08 | 0 of 39,963 | 1.5e-07 |
| rational minimax, split Clenshaw | **1.433e-07** | **1.210e-07** | 0 of 39,963 | 1.5e-07 |
| rational minimax, Horner | 1.433e-07 | 1.210e-07 | 0 of 39,963 | 1.5e-07 |
| chebyshev, split Clenshaw, fp16 budget | 1.069e-07 | 1.069e-07 | 0 of 39,963 | 1.5e-07 |

Read the middle three columns together. **The packed lane is inside the 1.5e-07 the region-A float
fits are certified against on both builds**, and the per-order lane reads the same number as the
packed one in every row because the two lanes are one arithmetic there: the last column is a count of
zero, not a tolerance. Neither build has a lane over the bar and its sibling inside it, so the double
lane remains the reference both are read against, and there is no build on which a sibling has to
stand in for it.

The gate's float book carries a row for this axis, measured against the committed mpmath reference
grid at the lane's own bar, and it prints the same figures on the two-rounding build as on the fused
one: **56,694 cells**, delivered **1.03e-07** against **1.5e-07**, a ratio of **0.685**, with the
worst cell at `n = 0, x = 0.684828`. The batch entry's own row over the same cells, packing the
arguments axis and not this one, delivers 1.08e-07 on both builds, so naming this axis moves which
lane evaluates and not the figure the entry meets. The float route book is not red on either build:
the gate reports 0 of its 4 rows short by more than a tenth of the bar, the worst by 0.0915 of it, and
exits 0 on both.

**Outside region A the axis is not what is running.** Past `x = 11.8998` the entry answers from the
certified scalar single lane at the policy the caller named, one order at a time, which is the same
thing the per-order entry answers with — the axis names which lane runs inside its own interval and
nothing beyond it. That fallback is compiled into the library's translation unit while a caller's
per-order reference is compiled into the caller's, and the two agreeing bit for bit is a property of
the arithmetic they compile and not of the dispatch. That identity has to be carried by the spelling:
the region-B recurrence in the single-order float body written as a bare
product and difference is contracted by a compiler where it is allowed to and not where it is not, so
the entry's own loop and the identical call beside it — two inlined copies of one entry in one unit —
can return adjacent values. Measured over region B in that spelling, the entry's fallback and the
per-order lane
parted by at most **4.04e-09** at the worst (`x = 12.8164, n = 32`, from 6.4190026e-08 against
6.8225951e-08), which is 2.7% of the lane's published `1.5e-7` bar; in the contract sweep, where the
only region-B argument is the first one, 15 of the 33 orders at `x = 11.8998` differed and no other
argument did.
Region C, which reads no coefficient and names no multiply-add, differed in nothing, and order 0 at
every given argument differed in nothing either — it is the region-B seed and takes no recurrence
step. The step is spelled
as the backend's two-rounding multiply-subtract, which rounds the product and then the difference on
every build, so every unit that computes this recurrence computes the same number. No figure the
library publishes moves with the spelling: every row of its float book reads the same. The same bare
spelling survives in the float lane's *batch* recurrences,
which no entry this axis reaches — it is left where it is rather than moved under a figure that is
already published.

**What the packed lane costs, and against what.** Measured on one machine (Intel Core i7-9850H, Linux
perf under WSL2, `instructions:u` and `uops_retired.retire_slots:u`), 2,048,000 calls of
`BoysAllOrdersF32(32, x, out)` over 1,024 log-uniform arguments in [1e-3, kX0) at 2,000 repetitions,
67,584,000 output values, one variant per run:

| route | instructions | retired slots | slots per call | slots per value |
| --- | --- | --- | --- | --- |
| shipped `BoysAllOrdersF32` (a seed and a recursion) | **1,774,847,463** | **1,859,001,682** | 907.7 | 27.51 |
| the per-order loop this axis replaces | 17,004,791,935 | 18,024,497,457 | 8,801.0 | 266.71 |
| orders axis, gathered fetch | 5,521,695,364 | 6,856,442,627 | 3,347.9 | 101.45 |
| orders axis, composed fetch | 8,562,138,514 | 8,982,817,264 | 4,386.1 | 132.90 |
| orders axis, the entry the policy reaches | 5,548,334,305 | 6,897,521,696 | 3,367.9 | 102.06 |

**The axis packs, and it is not the fastest thing on this lane.** Against the per-order loop it
replaces, the entry retires **3.06** times fewer instructions and **2.61** times fewer slots: eight
orders are summed in one register where eight fits were summed one at a time. Against the float lane's
own default entry it retires **3.13** times *more* instructions and **3.71** times more slots, because
that entry is one seed fit and a downward recurrence across all 33 orders — it pays for one fit where
this lane pays for eight groups of them. A caller naming this axis is choosing the per-order lane's
shape rather than the cheapest shape this lane has, and the axis is served because it was named.

**Which fetch the entry takes, and why it is not the double lane's answer.** Both counters put the
gathered fetch ahead of the composed one here — **5,521,695,364** against **8,562,138,514**
instructions and **6,856,442,627** against **8,982,817,264** slots — which is the reverse of the
double lane, where the gather is a microcode assist and loses on slots. Eight floats fill one gather
where four doubles filled a microcoded one. The two fetches are one lane value for value, which the
lane's own test asserts bit for bit over every scheme and the whole sweep, so this is a choice of
instruction and nothing else, and the entry takes the one this lane's own counters prefer.

**Where the entries are.** The float lane's two fetches are `BoysAllOrdersF32Simd` and
`BoysAllOrdersF32SimdComposed`, and the policy a consumer names reaches the first through
`BoysAllOrdersF32`. The
float lane carries the computation budget as a fourth parameter of that entry — `BoysBudget::kFloat`
and `BoysBudget::kFp16` are certified against different bars, 1.5e-7 and 1e-7, so a lane that
answered an fp16 policy with the kFloat degrees would deliver the looser figure under the tighter
name.

**Re-measurement.** As for the double lane, every figure above is a property of one build's code and
one machine's microarchitecture, and the counters are re-read with
`benchmarks/boys_across_orders_benchmark.cpp` (`--variant=orders-f32-…`), whose header carries the
command. The entry's own row is `--variant=orders-f32-orders-axis`, which calls the public
`BoysAllOrdersF32` on the orders policy and so measures the fetch the entry actually selects.

### The far region's own lane, and the three arithmetics behind that region

Regions A and B are reached through the entries a caller names. Region C — `kX1` and every argument
above it — is decided by three arithmetics, and a call reaches one through the lane's default entry
or by naming the arm. The default is the bare asymptotic seed and its upward recurrence: the
cheapest arm, whose guarantee is the F_0-scaled 1e-13 of the ladder's first rung, which is not a
relative bound. Its worst measured cell in the default entries' span is n = 32, x = `kFlatHi`, at
0.288 of the bound; at n = 32 just above x = 31 its relative error is 1.396. The corrected seed is
the upward recurrence seeded and stepped correctly, carrying the seed's own `erfc(sqrt(x))` error
and restoring the `exp(-x)/2` term the asymptotic step drops. Its published figure is 2^-45
relative (2.842e-14); its measured worst relative error is 2.884e-15 over the gate's 75,438
region-C cells. The third is a stored scaled table, read rather than recursed, with
a published relative figure of 2^-49 (1.776e-15) over its span. `BoysFarRepresentations` carries
each arm's figure and the form it is stated in, so a consumer can see what a name buys before
choosing it.

**The scaled table's figure is a reading and not a partition-independent bound.** The stored
table's partition is a placeholder — equal width at one degree, over 22 intervals from `kX1` to the
right edge at 117.0, marked a placeholder in `include/boys/boys_coefficients_d_far.hpp` — and its
figure is a swept maximum over that placeholder, so the row says what the shipped placeholder
delivers. The default's bound is the bare ladder's F_0-scaled 1e-13 of the ladder's first rung;
the corrected seed's is the 2^-45 relative figure, served by name.

**The across-arguments lane belongs to this region.** Above the fits the recurrence is a ladder, so
the orders axis has no lane to trade away there, and the far region is where an argument-packing
lane is free. The batch entries hold four arguments — the width of the tier's own double register —
and hand them to the lane; a run too short to fill the register takes the ungrouped body one
argument at a time. The lane is the per-argument body's arithmetic operation for operation, so its
acceptance is equality and not a bound, and the half-exponential it needs — a library call — is
formed by the caller, per argument, through the same `RegionBHalfExp` the per-argument body reads.

**The lane is built in two legs of one arithmetic**, and the leg is a template argument rather than
a build flag: the *fused leg* (`LadderLeg::kFusedLeg`, instantiated in `src/boys_orders_simd.cpp`)
and the *asking leg* (`LadderLeg::kAskingLeg`, in `src/boys.cpp`). Each leg is defined in exactly
one translation unit — the one that does or does not license the fused instruction set — with the
declarations in `include/boys/boys_impl.hpp` keeping every other unit from emitting a second
definition for the link to choose between.

## The division form: how each recursive step divides

Every lane that reaches one order from another ends each step in a division. The division form says
how that division is spelled, and it is a policy axis beside the route, the scheme, the partition and
the packing axis:

| form | what one step does |
| --- | --- |
| `kExactDivision` | divides: one division per step |
| `kPlainReciprocal` | forms the divisor's reciprocal once and multiplies it through the ladder — one reciprocal per divisor, one product per step |
| `kRefinedReciprocal` | the plain form with the correctly rounded quotient recovered from the product, by the product's error and one fused multiply-add per step |

The axis governs **the divisions inside the recursions**: the upward ladder of region B, the
asymptotic ladder of region C, and the downward ladder the batch entries run over region A. It
reaches nothing else. A stored region-A fit is summed and never divided, so an order answered by
reading its own fit is the same number under all three forms — which is why this axis needs no
per-cell coverage rows where the packing axis and the partition have them.

**What the default is, and why.** A caller who names no form gets `kRefinedReciprocal`. The
refinement recovers the correctly rounded quotient from the product, so this form is bit-identical
to exact division while costing what the plain form costs where the real workload lives; that is the
measurement behind it, and the plain form is the one to reach for when the ladders are long. Read
at the per-call entry over eight interleaved rounds, both reciprocal forms came out about a quarter
cheaper than exact division on a molecular stream. The three forms are all carried, and which is
cheapest is a property of the host rather than of this library.

**Which paths carry it.** Every entry that takes a policy carries it. That includes the
across-orders packed lane, whose packed interval divides nowhere: what the form selects there is the
arithmetic of the certified scalar single lane the entry falls back to outside the packed interval,
on a host without the vector tier, and past the uniform grid's end. A caller naming
`kPlainReciprocal` together with `PackAxis::kOrders` is served plain steps on every order the packed
lane hands over.

**The path that does not carry it.** None. The **device lane** carries it too: `DivisionForm` is a
trailing parameter of every launched entry, `DeviceOptionAxis::kDivision` crosses each entry of the
device option space with all three forms (`boys_cuda_options.hpp`), and the device probe reports, in
every row it prints, the form that row was measured at. What a device lane publishes is one figure
per form where the forms deliver different figures — the float and double device lanes' rows state
one figure each, which all three forms deliver inside, and the half lane's row states the plain
reciprocal's own term beside its base (1e-7 + 1e-7 = 2e-7), because at a subnormal result that form's
rounding leaves the base. A caller who names a form on the card is served that form's arithmetic
there as here.

**The float lane's plain reciprocal carries its own figure.** The all-orders entries' region-A
downward ladder divides by the step's constant rather than by the argument, and that step reads the
form the policy names. The plain reciprocal rounds once more there, which takes the ladder past the
lane's base: the gate's own reference grid reads 1.7514e-07 at n = 0, x = 9.74055, where the lane's
exact and refined forms deliver 1.08354e-07 at worst. So the lane publishes a term beside its base
for that form — `2^-22 · F_n(x) + 1e-7`, or `1.5e-7 + 1e-7` where the floor is the larger — and
`BoysAccuracyGuaranteed` answers it when the caller names the form. Those three figures are absolute
readings of one cell, printed here as measurements; the lane's figure is the one above, and the term
is that cell's own cost — 6.67e-8, the gap between the two readings — stated in its published form
as 1e-7. The same term sits on the half
lanes' base, whose entries run the fp32 engine's bodies.

**Reproduction.** The option probe measures the axis and names the form in every row it prints:

    cmake --build build --target boys-option-probe
    ./build/Release/boys-option-probe      # the config directory is your generator's

Each cell's row carries the form it was evaluated at, so the figures for the three forms of one
(cell, precision) come from one run and one workload. The forms a build carries, with the name a
report prints each under, are the rows of `BoysDivisionForms()`.

## Large arguments, and the boundaries at x = 11.8998 and x = 28.9893

For x at or above 28.98933773882074 the library uses a single closed-form asymptotic result.
**Nothing relaxes it**: region C carries the lane's own figure, 1e-13 of the value, like every other
region. The region is served by the three arithmetics *The far region's own lane* above describes,
and one of them — the stored scaled table — reads a partition the header marks a placeholder, so the
figure that table's own row states is a reading of that placeholder rather than a bound; the region's
bound is the recurrence's.

Its accuracy is set by where the asymptotic form starts being used. Moving that start point trades
accuracy against nothing: the evaluation costs the same wherever the boundary sits, so moving it
saves no work.

Below about x = 16 the asymptotic form is outside the range where it is valid, and the error grows
smoothly there, with no sudden jump. But the size of the error is real, and below that boundary it is
stated **relative to the function's own value**: the largest such error is **5.6e4**, at order 32 and
x = 14.0468, and at x = 15.936 the same quantity is **5.6e3**. The figure the lane carries is stated
in that same form — 1e-13 of the value — so the two are on one scale: inside the sub-16 part of the
branch the accuracy is almost eighteen orders of magnitude away from the figure. A caller evaluating
there should expect that, and should not read the figure as covering it.

## Every combination: its bound, its delivered figure, and its tolerance

The lanes above are one axis of five. A call is a lane, a fit route, an evaluation scheme, an
interval partition and a packing axis, and the library offers the product of
all five: **2 routes × 2 schemes × 3 partitions × 2 axes, in 8 lanes — 192 combinations.** Each of
them is a cell the accuracy gate counts: certified and published, refused with the library's own
reason and owed, or a device cell this host cannot run. The eight lanes are the host's double, single,
half and bfloat16 lanes and the device's own `kFp64Device`, `kFp32Device`, `kFp16Device` and
`kBf16Device`, which are the four precisions the CUDA surface's entries are built at;
`BoysLaneContracts()` publishes one row per lane and the count above is that list's eight rows by the
twenty-four combinations the four axes
offer, and no row of it is folded into another. A device class of the default-policy table
is one of those four by a question.
Each axis's own section above states what that axis changes. This one states the two figures a
combination has, how a program asks the library for each of them, how a program asks whether a
combination meets the error it needs, and which members of the space the library does not carry.

**The bound of a combination is its lane's figure, and no other axis moves it.** The
other axes change what a call *delivers* — which fits it reads, how many coefficients it sums,
whether it packs arguments or orders — and the guarantee each of them publishes is the lane's own
bound. The measured columns of the sections above are what those axes deliver;
the bound is here.

| Lane | The bound one value carries | The term that sits beside that bound | Named |
|---|---|---|---|
| double | the larger of `1e-13 · F_n(x)` and `1e-13 · F_0(x)` | — | `Precision::kFp64` |
| float | the larger of `2^-22 · F_n(x)` and 1.5e-7 | plus 1e-7 in the plain-reciprocal form | `Precision::kFp32` |
| half, fp16 | 1e-7 | plus half of the last representable digit of the returned value, claimed only where the value exceeds the sum; the format's digit is 2^-11 | `Precision::kFp16` |
| half, bfloat16 | 1e-7 | the same term, in this format's own digit — 2^-8 = 3.90625e-03, the coarser of the two | `Precision::kBf16` |
| float on a device | the larger of `2^-22 · F_n(x)` and 1.5e-7 | plus 8e-8 under the fast region-B exponential | `Precision::kFp32Device` |
| double on a device | the larger of `1e-13 · F_n(x)` and `1e-13 · F_0(x)` | — | `Precision::kFp64Device` |
| half on a device | 1e-7 | plus half of the last representable digit of the returned value, claimed only where the value exceeds the sum; and, under the plain reciprocal, its own 1e-7 beside that base and beside the same half-digit term — 1e-7 + 1e-7 = 2e-7 — because at a subnormal result that form's rounding leaves the base | `Precision::kFp16Device` |
| bfloat16 on a device | 1e-7 | the same base at this store's own digit — 2^-8 = 3.90625e-03, the coarser of the half lane's two — and the plain reciprocal's 1e-7 beside it, which is the fp16-device lane's own measurement of that form on the bodies this store runs | `Precision::kBf16Device` |

The host's two half lanes are two rows and not one, as the device's half lane's two stores are two:
the seam — the
build-defaults header `include/boys/boys_build_defaults.hpp`, and the `BOYS_BUILD_DEFAULTS` CMake
option a build points at its own replacement — keys a class by the format a return carries, so `Precision::kBf16` is the bfloat16 class's own name and
`Precision::kBf16Device` is that class's device counterpart, and the
pairs state one base at two formats' digits — `DefaultPolicy<Precision::kBf16, Shape>` resolves the
bfloat16 class and not the fp16 one, on the device half as on the host. What the two rows do not do
is impose a lane on a class: a
bf16 entry that names no policy is answered by the bf16 row.

The device's four lanes are four rows and not one: each is its own precision of the CUDA surface
(`boys/boys_device_tables.hpp`, `BoysDeviceLane`), and the figures above are the ones those lanes'
own entries publish — `boys/boys_cuda.hpp` states the larger of `1e-13 · F_n(x)` and
`1e-13 · F_0(x)` for the double entries,
the larger of `2^-22 · F_n(x)` and 1.5e-7, plus its fast member's 8e-8, for the float ones, and `1e-7 + ½ ULP` for the half
ones, the same base the host half lane publishes, stated on the device's own entries rather than
borrowed from the host's.

A combination carries **the lane's published form at the cell, plus the terms that sit beside it**,
the same arithmetic the specification's contract table states lane by lane. The rows in the table
above are the contract. `BoysLaneContracts()` is the library's own list of the figures those lanes
were published with, and it states the absolute readings the double and float lanes' runs measured —
5.5e-14 for the two double rows and 1.5e-7 for the two float ones. **Those readings are
documentation and not the accessor's answer.** `BoysAccuracyGuaranteed` evaluates the contract at the
`(n, x)` it is asked about: on the double lanes that is `1e-13 · F_0(x)`, which is `1e-13` at x = 0 —
above the list's 5.5e-14 there — and below it wherever `F_0(x)` falls under 0.55, at x = 30 reading
1.61802e-14 against the list's 5.5e-14. So the list is the stricter claim below that crossing and the
looser one above it, and only the contract is a promise. The half rows, on either side of the device
seam, are the same figures in both places: their base is the fp32 engine's arithmetic stated
absolutely beside a term of the returned value's own last digit, and neither moves.

**Two figures, two questions, and their names say which is which.**
`BoysAccuracyGuaranteed(precision, n, x, route, scheme, axis, granularity, form)` answers *is this
combination at least this accurate at this cell*: its `value` is the contract above, evaluated at
`(n, x)` and at the form named. `BoysAccuracyDelivered(...)` answers *which of these two
combinations has been measured to do better*: its `value` is the worst of the rows the combination
names, each of which publishes what it was measured to deliver. Both return an `AccuracyFigure`
whose `reading` field says which of the two figures it is, so neither can be read as the other; the
delivered figure is a **measurement of the fits the combination names** and is never a bound, and
the guaranteed figure is a **bound** and is never a measurement. The half lanes' published form adds
half of the last representable digit of the value the call returns; that term is a property of the
returned value and stays in the row's sentence, so the figure the accessor answers is the base and
the terms the lane documents beside it.

**The delivered figure is a floor on a whole call's error and not the whole call's figure.** The
rows it maximises over are the *fits'* own figures, and a call adds its recurrences over them, so
the gate measures a whole call at or above it. It also prints the 16 rows of this grid's sweep where
the delivered figure sits above the whole call's measurement and does not fail the run on them:
those two are measurements of the same quantity taken two ways, the fit's own dense sweep and this
gate's reference grid, and the certified-routes table above records that the grid is the coarser of
the two and reads under on a fit that equioscillates. What a whole call delivers is the gate's
measurement, and the gate's combination table is where that figure lives for every combination.

**A combination the library does not carry returns no number.** Both accessors return
`available == false`, `value == 0.0` and a `reason` carrying the library's own sentence for the
refusal — the same sentence the gate prints beside the row. A cell outside the documented domain is
refused the same way: the bound is a statement about `n` in `[0, 32]` and `x >= 0`. A caller cannot
mistake a refusal for an accuracy. The delivered accessor is absent as well for the half lane, whose
error is dominated by the format's quantum at the returned value rather than by the call.

### What the space carries, and what it refuses

The gate crosses the whole space, prints one line per combination — its measured delivered figure
beside the bound its lane publishes — and ends the block with its own arithmetic. A row of that
table names the five axes and prints the run's four figures: `fp64, chebyshev, split-clenshaw,
shipped, orders | <cells> cells | <outside> outside | <delivered> delivered | <bound> bound |
certified and published`, and a refused one carries no figure at all, only the library's own reason.
The block's own last lines have this shape. Every count in them is **the run's, not the library's**:
the gate prints what it measured in the tree it was built in, on the machine it ran on, so the
numbers below are written as the quantities they are rather than as figures this document asserts:

    COMBINATIONS: <measured> of <total> member(s) of the option space are certified and published
                  <refused> refused with the library's own reason and owed
                  <limits>  call-site limit(s) name unbuilt work and are owed the same way
                  <apart>   not runnable on this host, counted apart and not against the library
                  <unaccounted> offered and covered by no cell of this block
                  <outside> delivering outside the bound its lane publishes
    the arithmetic: <measured> + <refused> + <apart> + <unaccounted> + <outside> = <total>
                   the space read off the tables a second way: the same total over its lane(s),
                   route(s), scheme(s), partition(s) and axis(es)

There are three states and no fourth: certified and published, refused with the library's own reason
and owed, or not runnable on this host. **A combination the library offers and no row measures lands
in the unaccounted count and fails the run**, so a hole cannot go quiet; one that runs and delivers
outside the bound its lane publishes lands in the last and fails it the same way. **Both of those are
zero in any run this book is held to**: every member the accessor offers is either measured by a row
or counted under the two books that are not the library's to answer for.

**Which members land in "not runnable on this host" is a property of the build, the machine and the
arms the gate launches, and this document does not record it.** A configuration built without CUDA
counts the device lane's members there; a configuration built with it measures the device lanes its
arms launch and counts the rest apart with the reason, the figures being that card's, as every
device figure is. What the contract fixes is the rule and not the population: a member this run
cannot execute is counted apart and named with the reason — no card, no entries, or no arm of this
gate for that lane — and it never fails the run — while a member the library carries and no row
measures lands in the unaccounted count and does.

**The refused book reads zero, and that is the state the space is held to.** **The rational route over
the uniform grid** is the fit for the grid's own intervals, which are fixed by a width law rather than
cut by a criterion, and it is derived, emitted and served on the host and the device alike, on every
lane. A combination with no derived fit is refused where it is named, with the reason, rather than
answered from another partition's fits; the space carries none, which is why the refused count is zero
in the run above.

### The bound the accessor guarantees beside the figure it was measured to deliver

The gate reads both accessors for a combination in every lane and prints what each answers beside
the contract it composes for the same cell and the figure the whole call was measured to deliver.
The headings name the numbers by what they are, because they are not interchangeable: **`bound` is
what a caller may rely on at `n = 0, x = 0`, `delivered` is what the combination's fits were
measured to deliver.** One combination per lane, from this run:

| Combination | `bound` — `BoysAccuracyGuaranteed` at n = 0, x = 0 | `delivered` — `BoysAccuracyDelivered` | The contract at the same cell | What the whole call measured | Where each figure came from |
|---|---|---|---|---|---|
| fp64, chebyshev, split-clenshaw, shipped, arguments | 1e-13 | 2.45899e-14 | 1e-13 | 5.59478e-15 | bound: throughout, every region. delivered: `BoysFitRoutes()`, `BoysFitGranularities()` and `BoysEvalSchemes()` |
| fp32, chebyshev, split-clenshaw, shipped, arguments | 2.38419e-07 | 1.23617e-07 | 2.38419e-07 | 1.7514e-07 | bound: every region, at exact division and the refined reciprocal. delivered: `BoysFitRoutesF32()` |
| fp16, chebyshev, split-clenshaw, shipped, arguments | 1.5e-07 | no figure | 1.5e-07 | 0.0002438 | bound: plus half of the last representable digit of the returned value, claimed only where the value exceeds the sum. delivered: no row of this library measured a half-typed return |
| fp32-device, chebyshev, split-clenshaw, shipped, arguments | 2.38419e-07 | 4.44089e-16 | 2.38419e-07 | 1.48716e-07 | bound: plus 8e-8 under the fast region-B exponential, which is the corrected seed's own contribution — the term its fast member adds, and this class's entry does not select that member. delivered: `BoysFitRoutes()` |
| fp64-device, chebyshev, split-clenshaw, shipped, arguments | 1e-13 | 2.45899e-14 | 1e-13 | 2.22045e-16 | bound: the CUDA fp64 row states the same contract as the CPU double lanes, the larger of 1e-13 × F_n(x) and 1e-13 × F_0(x), at the cell asked. delivered: `BoysFitRoutes()`, `BoysFitGranularities()` and `BoysEvalSchemes()` |
| fp16-device, chebyshev, split-clenshaw, shipped, arguments | 1e-07 | no figure | 1e-07 | 0.0002438 | bound: plus half of the last representable digit of the returned value, claimed only where the value exceeds the sum. delivered: no row of this library measured a half-typed return |
| bf16, chebyshev, split-clenshaw, shipped, arguments | 1e-07 | no figure | 1e-07 | 0.00195088 | bound: the lane's row states 1e-7 plus half of the last representable digit of the returned value; this format's digit is 2^-8 = 3.90625e-03, and the claim holds only where the value exceeds the sum. delivered: no row of this library measured a half-typed return |
| bf16-device, chebyshev, split-clenshaw, shipped, arguments | 1e-07 | no figure | 1e-07 | 0.00195088 | bound: the row's base is 1e-7 plus half of the last representable digit of the returned value; this store's digit is 2^-8 = 3.90625e-03, and the claim holds only where the value exceeds the sum. delivered: no row of this library measured a half-typed return |

**The delivered figure is a measurement of the fits and never a bound, and the bound is never a
measurement.** A reader ranking two combinations compares `delivered`; a reader deciding whether a
calculation is safe reads `bound` at the cell it will evaluate. The fp64 row above is where the
difference bites: at `n = 0, x = 0` the same combination is guaranteed 1e-13 and was measured to
deliver 2.45899e-14, so a caller needing 5e-14 is inside the measurement and not inside the
guarantee there — and at a larger `x` the contract's figure falls and the caller's question can
answer differently at the same combination. The gate fails the run if `bound` differs from its own
composition of the contract at the same cell in any digit. It prints, but does not fail on, the rows
where `delivered` sits above what the whole call measured: those two are measurements of the same
quantity taken two ways — the fit's own sweep against the gate's reference grid — and the gate's own
table records that its grid is the coarser of the two and reads under on a fit that equioscillates.

`bound` and the gate's composition are one number read two ways rather than two numbers that agree
today. The accessor computes its figure inside the library from a `BoysLaneContracts()` row and the
contract's multipliers at the cell asked; the gate composes the same figure from that same row and
the two function values at the same cell by its own arithmetic, and fails the run when the two
differ in any digit. They are two paths over one statement, so a change to a lane's contract moves
both or the run goes red. The fp16 row is the ceiling's half-ULP term at work: the base figure is
what the accessor returns, and the term of the format is added by the row's own criterion rather
than measured — the fp16 lane runs the single-precision engine's own bodies, so the whole call there
measures 0.0002438, the half format's own digit at the returned value. The gate counts the cells
where the returned value falls at or below the floor rather than passing them as covered.

The device row's `delivered` figure comes from `BoysFitRoutes()` while its `bound` is the device
lane's own contract: the delivered accessor maximises over the fits the combination names, and the
rows it read are the ones its own `source` string names. It is not a measurement of that lane — the
figure for a device lane is a card's, and a gate built with CUDA is where it is taken.

### Asking whether a combination meets a tolerance

A caller that has a target rather than a comparison asks `QueryCombination(precision, n, x, route,
scheme, axis, granularity, tolerance)`, where `tolerance` is the absolute error it needs. The answer
is a `CombinationCoverage`: a `verdict`, the request, both figures, and — where the verdict was
decided by the measured figure rather than the bound — that figure's own `source`.

| `ToleranceVerdict` | What it means |
|---|---|
| `kGuaranteedInside` | the bound this combination carries at the cell is at or below the request: safe to rely on |
| `kDeliveredInside` | the bound is above the request and the figure the fits were measured to deliver is at or below it: at the target in what has been measured, and **not** covered by the guarantee |
| `kOutside` | no figure this library holds for the combination is at or below the request |
| `kNotCarried` | the combination is not carried, or the cell is outside the documented domain: no verdict, no figures, and the library's own reason |

The verdict is decided by the bound first, so `kGuaranteedInside` is the only state a calculation's
safety can rest on. Asked of **fp64, chebyshev, split-clenshaw, arguments, shipped** at
`n = 0, x = 0` — bound 1e-13, measured at 2.45899e-14 — the four answers are:

| The caller asks for | The bound | The measured figure | The answer |
|---|---|---|---|
| 2e-13 | 1e-13 | 2.45899e-14 | **yes** — the bound is at or below the request |
| 1e-13 | 1e-13 | 2.45899e-14 | **yes** — at the bound itself |
| 2.45899e-14 | 1e-13 | 2.45899e-14 | **at the target in what it delivers, not in its guarantee** — the bound is above the request and the measured figure is at it |
| 1.2295e-14 | 1e-13 | 2.45899e-14 | **no** — neither figure is at or below the request |

Each answer carries the request and both figures, so the reader can check it against the numbers
that decided it rather than take it. **Ask at the cell your calculation evaluates**: the bound is a
figure at `(n, x)`, so the same combination can answer yes at one argument and no at another.

A combination the library does not carry is `kNotCarried` with no figure and no verdict, and the
sentence is the accessor's own, so the two kinds of refusal stay apart here as they do at the
accessor. The refused book reads zero above, so both are calls the space does not have
rather than members of it, and the two sentences are the enumeration guard and the lane axis:

| Asked of | The answer |
|---|---|
| a value outside the enumerations this library publishes — a route, a scheme, a packing axis or a partition no table of it names | no verdict, no figure: *the value named is outside the enumeration this library serves, so it names no combination: name a route, a scheme, a packing axis and a partition from the enumerations this revision publishes* |
| a precision no lane of this library has — a combination the space does not contain | no verdict, no figure: *no lane of this library has that precision* |

The first names the axis the call left the space on and hands back the enumerations to name it from;
the second names a lane no row of this library describes. Both are refusals and neither is a figure,
which is what they have in common — the sentence is what tells a caller which of the two it is
holding.

Checked over the whole cross, the two accessors and this entry agree: **the recorded run's 192
combinations are carried or refused with a reason, and 0 of the carried ones disagreed** — every carried combination asked at
the figure its lane publishes answers inside it, asked at half of that figure answers outside it,
and every lane publishes a figure to halve. The refused book reads zero above, so no combination is
left to answer with no verdict and no figure; a member the library has not derived would be
asked the same question and would answer with the accessor's own reason.
Those counts are the accuracy gate's own tolerance block, and the block this page quotes is the one
the gate's recorded run carries — `tests/data/boys_accuracy_gate_run.txt`, whose build's lane table
is the eight rows `BoysLaneContracts()` publishes.
`boys-consumer-umbrella` — a check whose translation unit includes `<boys/boys.hpp>` and nothing
else, and links the library — prints the same comparison in its accuracy section, and its four
requests above are its own.

The gate's own lines for the tolerance question, as that recorded run has them:

    the tolerance query: 192 carried row(s) asked at the figure each row is judged by and
                  answered inside it, 192 of them asked at half of that figure and answered
                  outside it, 0 row(s) whose lane publishes no figure to halve, and 0
                  refused row(s) answered with no verdict and no figure. 0 disagreement(s)
                  with the figures the two accessors answer

The block above is the comparison as the recorded run took it: eight lanes by the twenty-four
combinations the four axes offer is **192 combinations**, and the run asks all of them. The 192 rows
are every member of the option space, and the members a host-only build cannot run answer from the
accessor's own tables like the rest, because the query reads a table rather than a measurement. None
is refused; a member the library has not derived would be asked the same question and would answer
with no verdict, no figure and the accessor's own sentence rather than with a number.

## The default policy, per device, precision and shape class

A caller that has chosen a precision and a shape and nothing else writes one name. **A default
belongs to a class — one device, one precision and one shape of question — and not to a precision
alone**, and an entry that names no policy at the call site is answered by
`DefaultPolicy<Precision, Shape>`: the class's own row in
`include/boys/boys_build_defaults.hpp`, which the four `DefaultPolicy*` names below coincide with on a
class whose row is the five and not otherwise. The device lane's default is one name, stated at the
end of this section. This section states what each name selects and the bound it carries.

**A class's default is its own row, and the seam's seven are stated choices.** A class's row carries
the combination its entries compile when the call site names no policy; the marker above the row
says how its winner was reached, and its last two cells say whether a run ranked the combination or
the file chose a cell. On this host the measured cells are the 2026-11-05 run's winners, and the
float and fp16 lanes' division forms are the file's own stated choice (the row says so). **The
seam's seven names (`SeamPolicy<>`) are the fallback a class with no row resolves to, not a ranking
of an axis**: their scheme and partition members are fixed in the header (`kHorner`, `kNarrow`), and
a class's row may differ from them. The committed transcript of the full protocol is
`tests/data/boys_option_probe_report.txt`: it ranks the whole space, while the default rows' own
records name the runs their figures came from. Its tables carry every member of the six axes it
crosses, and on it the uniform partition leads the fp64 single class — 115.55 against 286.42 ns
per argument for the fastest narrow row, which is on the committed Chebyshev route; the fastest
rational-route narrow row is 411.77 (`single-batch-narrow-rational-minimax-plain-reciprocal-fp64`). The route and the packing axis
are ranked by it too: the run's winners name the Chebyshev route in every host class and the
arguments packing axis in seventeen of the twenty, and no host row moves its route cell while one
moves its packing cell. Which member is faster is a property of the host, its flags and its card, and the
probe is what a consumer runs where they deploy. Setting
any of them from a run is one line
per name in `include/boys/boys_build_defaults.hpp`, the file a build's defaults are read from: a
build replaces that file with its own seven rather than editing the tree, which is what lets a
consumer set them for the machine they deploy on without touching a library header
(`BOYS_BUILD_DEFAULTS`, CONTRIBUTING.md), and the entries that name no policy then compile those
choices at no run-time cost. **One of the host five a build cannot move**, and it refuses at compile time
with the library's own reason rather than compiling something else: the packing axis, because an
entry that produces one order has no second order to pack into a vector lane. The uniform member of
the fit granularity is carried: the four batched bodies hand a policy naming the grid to the path that
reads it, and the accuracy gate's entry book measures those cells as rows. Whether a build *naming*
that member compiles is measured rather than left open here: class rows naming it are carried by
`tests/build_defaults_uniform.hpp`, and the `Build defaults (the grid's row built and tested)` step of
`.github/workflows/ci.yml` configures that header, builds it and runs its suite on two legs. Setting the
packing axis to what the library already runs is fine; setting it to another member is a build that
does not compile. The device lane's own two are named in that same file: the division form its
entries take is `BOYS_BUILD_DEFAULT_DEVICE_DIVISION_FORM` and the region-B exponential its tables
read is `BOYS_BUILD_DEFAULT_DEVICE_REGION_B_EXP`, and `boys/accuracy.hpp` reads each once, as
`boys::kDefaultDeviceDivisionForm` and `boys::kDefaultDeviceRegionBExp` — of which
`boys::kDefaultRegionBExp` in `boys_device_tables.hpp` is that same constant spelled for the lane.
A build that replaces the seam moves the device default too, and a replacement that leaves either
name out fails to compile at that name rather than taking the committed value silently. *What is
not claimed*, at the end of this page, names the lanes
nothing here was measured on.

| Precision | Name | Fit route | Scheme | Granularity | Packing axis | Engine budget |
|---|---|---|---|---|---|---|
| double | `boys::DefaultPolicyFp64` | chebyshev | Horner | narrow | arguments | none — the double lanes read no budget |
| float | `boys::DefaultPolicyFp32` | chebyshev | Horner | narrow | arguments | `BoysBudget::kFloat` |
| fp16 | `boys::DefaultPolicyFp16` | chebyshev | Horner | narrow | arguments | `BoysBudget::kFp16` |
| bf16 | `boys::DefaultPolicyBf16` | chebyshev | Horner | narrow | arguments | `BoysBudget::kFp16` |

The route column is the lane's Chebyshev table; the scheme reads the fits the lane sums by Horner's
rule on their monomial form; the granularity is the narrow partition, a piece cut to the width the
proved truncation bound supports at the bar it is read under rather than the committed partition's
per-order region-A pieces and its single region-B seed; and the packing axis is the arguments axis, the one a call
has whether or not anybody names it. What the other member of each axis costs and buys is in *The
two fit routes*, *Interval granularity*, *The evaluation scheme* and *The packing axis* above.

**What the defaults moved is a value and not a contract.** The scheme and the partition are each a
choice between two ways of computing one answer: both schemes sum one fit, and both partitions cut
one fit, each certified to its own published bound, so neither move costs accuracy. What a caller who
reads a bound off this page relies on is that bound, and it is the lane's own at either value.

**The bound each name carries is the lane's own**, stated above and not restated here: `1e-13 ·
F_n(x)` for the double single and double batch entries alike, over the whole of x >= 0, and `2^-22 ·
F_n(x)`, or 1.5e-7 where that is the larger, for the float lane, plus 1e-7 in its plain-reciprocal form; the half lanes carry a published base of `1e-7`, above the fp32 engine's measured delivered
worst of 6.36e-8, plus half of the last representable digit of the
result. A call that names an axis is judged against that axis's section rather than against this
table.

**Why four names and not one.** The fp16 and bf16 lanes are the float engine under the fp16 budget,
and the budget is the axis that differs: their region-A and region-B degrees are cut for a 1e-7
budget where the float lane's are cut for 1.5e-7, so the two budgets
select different arithmetic. One default for every precision would be the float
lane's budget imposed on the half lanes. The four names are one per lane and not one per budget:
`DefaultPolicyFp16` and `DefaultPolicyBf16` are one policy type — one engine at one budget, a policy
carrying no format cell — named twice so that a document can cite the format its reader uses. Neither
name is a class's default. The two half formats are two classes, each with its own row in the seam
(`DefaultPolicy<Precision::kBf16, Shape>` for the bfloat16 one), and the bf16 class's all-orders row
is not the fp16 class's: the two entries that row answers part on the route, which is what the check
below measures and prints.

**The half lanes' entries take a policy, and their default is their own class's row.** `BoysSingleF16`,
`BoysAllOrdersF16`, `BoysFixedNF16`, `BoysAllNF16` and `BoysAllNAtOrdersF16` take a `Policy` template
parameter defaulting to `DefaultPolicy<Precision::kFp16, Shape::…>` at their shape, and
`BoysSingleBf16` and `BoysAllOrdersBf16` the same at `Precision::kBf16`. So an entry runs its class's
row when the call site names no policy, and a caller who wants the half lane's own five writes
`DefaultPolicyFp16` or `DefaultPolicyBf16`. The check below holds the entries to the class rows —
that is the pair whose arithmetic a caller gets — and the two lane names are what this page cites.

**The device lane's default is one name**: `boys::kDefaultRegionBExp`, which is
`RegionBExp::kAccurate` — the library
exponential, and the arithmetic the f32 batch bodies have always run. `BoysCuda::SingleF32` and the
device-callable `BoysDeviceSingleF32` are the two entries of the lane that take it as a choice; every
other entry of the lane carries the same exponential and offers no choice of it. The lane takes no fit route, no scheme, no budget, no
packing axis and no partition, so a caller that has chosen a device precision and not named the
exponential has chosen everything the lane has to choose.

The device lane's bounds are the CPU lane's, precision by precision: CUDA fp64 the double lane's
figures, CUDA fp32 at `RegionBExp::kAccurate` the float lane's 2^-22 · F_n(x), or its 1.5e-7 floor where
that is the larger, in every region and at every division form — the device float row states no plain-reciprocal term beside it (the table
above) — and CUDA fp32 at `RegionBExp::kFast` that bound plus the corrected seed's own
contribution — the region-B exponential section above states it, and the device gate measures
it.

**The device lane runs the build's multiply-add route, and reports it.** The multiply-add route is a
build fact rather than a call-site argument, and one selection serves both lanes: `BOYS_MULADD_SEPARATE`
chooses whether every multiply-add the arithmetic is built from is the fused step, one rounding, or the
separate step, a rounded product followed by a rounded add. Both spellings of the device lane's step are
written out in the lane's own headers — the separate step is a fused step with a zero addend followed by
the add — because a device compiler contracts a bare `a * b + c` into the fused step on its own, which
would deliver the fused route to a build that selected the separate one. A caller reads the route the
device arithmetic runs off `BoysCuda::MulAddRouteInForce()`, the device's counterpart of the CPU lane's
`RouteInForce<T>()`, and the lane's headers read the selection from one definition, so the route a device
figure was produced under is read rather than inferred from a compiler flag.

**The run that prints it.** The command prints the route in force beside the one this build selected,
then runs the lane's arithmetic at both routes and at the build's own selection:

    cmake --build <build> --target boys-cuda-route-tests   # needs -DBUILD_CUDA=ON
    <build>/Release/boys-cuda-route-tests

Each of the three is compared against the exact host reference: the fused route against `std::fma`, the
separate route against a rounded product followed by a rounded add. The rows that carry the figure are
how many of the compared cells the two routes part on — the route is a choice of arithmetic and not a
spelling of one — and that the arithmetic the build delivers is the reported route and not the other
one. The same checks run over the uniform ladder the batch entry launches, in both stored forms and
both precisions, and once through the shipped entries themselves — `BoysCuda::AllOrdersF64Uniform`
and its three siblings, whose arithmetic the library's own translation unit compiled — so the route is
shown to reach the arithmetic that produces a batch figure, and to have reached the build's kernels
rather than only the reader's.

**The run that prints these figures.** The first command prints the identity of each name and the
in-force default as numbers rather than as a checkmark:

    cmake --build <build> --target boys-consumer-defaults
    <build>/Release/boys-consumer-defaults      # the config directory is your generator's

It prints one line per entry: the cells compared between the name and the same entry with no policy,
how many of them differ, and the worst difference between the two — zero on every identity row,
because the name and the in-force default are one call and not two spellings of one arithmetic. Its
last two rows compare a half lane against the float lane's default, where the budget decides
the arithmetic, and print the number of cells the two part on; that is the figure behind the four names.
The device lane's default is printed the same way by a check of its own, which a CUDA build
compiles into two translation units because the lane's headers split that way — the batch entry's
header is a host header, and the device header is what a `.cu` may include:

    cmake --build <build> --target boys-consumer-cuda-defaults   # needs -DBUILD_CUDA=ON
    <build>/Release/boys-consumer-cuda-defaults

It holds each default to its name at compile time, where two spellings of one entry compare equal as
function addresses exactly when they are one instantiation, and runs the batch entry and the
device-callable entry on the card in both spellings, each of them beside `RegionBExp::kFast` as well,
so a printed row shows which arithmetic the default selected.

The second command prints the bound each name carries:

    cmake --build <build> --config Release --target boys-accuracy-gate   # needs -DBOYS_BUILD_TESTS=ON
    <build>/Release/boys-accuracy-gate --strict

which sweeps the documented entries and prints, lane by lane and region by region, the worst error
delivered beside the bound claimed. The device lane's figures come from `boys-cuda-accuracy-gate`,
which a CUDA build runs on the card it was compiled for.

## What is not claimed

**Speed.** No timing taken supports a speed claim for any lane. Every timing available was
taken on a loaded machine, on a card with no tensor cores, and with a double-to-single throughput
ratio near 1 to 32. **Performance is an open question.** Answering it needs a timed run on an
unloaded machine and on a card chosen to show the difference; the packed-half lane's advantage in
particular is a property of the card. Until then, no lane's cost may be assumed better than
another's.

**Tensor cores.** The packed-half lane cannot use them, and the reason is its shape rather than its
precision. Its work is a chain of one multiply and one divide per order, so there is no product of
two matrices for a tensor core to compute. The region-A transform lane is matrix-shaped and does use
them where a card offers the mode; that lane's own section states what each mode can carry.
