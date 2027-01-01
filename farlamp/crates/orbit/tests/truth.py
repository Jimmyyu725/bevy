"""Works out, with seventy digits, where orbits of every shape lead: the standard for `truth.rs`.

    python3 crates/orbit/tests/truth.py > crates/orbit/tests/truth.txt

Every line holds what goes in (mu, position, velocity, seconds) as the exact numbers a computer keeps, the position and
velocity that come out, and by how many metres and metres per second these change when each number that goes in is
rounded once. No arithmetic with sixteen digits can be expected to do better than that.

The independent reference solves Kepler's equation in universal variables from the state itself, not from the
lowest point, with Stumpff functions made by halving the angle.
"""

import random
from decimal import Decimal as D, getcontext

getcontext().prec = 70
ZERO, ONE, TWO = D(0), D(1), D(2)
PI = D("3.14159265358979323846264338327950288419716939937510582097494459230781640628620899862803482534")
TINY = D(10) ** -72


def dot(a, b):
    return sum((x * y for x, y in zip(a, b)), ZERO)


def norm(a):
    return dot(a, a).sqrt()


def stumpff(z):
    halvings = 0
    while abs(z) > D("0.05"):
        z /= 4
        halvings += 1
    c2 = c3 = ZERO
    t2, t3, k = ONE / 2, ONE / 6, 0
    while abs(t2) > TINY:
        c2 += t2
        c3 += t3
        k += 1
        t2 *= -z / ((2 * k + 1) * (2 * k + 2))
        t3 *= -z / ((2 * k + 2) * (2 * k + 3))
    c1, c0 = ONE - z * c3, ONE - z * c2
    for _ in range(halvings):
        c3 = (c2 + c0 * c3) / 4
        c2 = c1 * c1 / 2
        c1 = c0 * c1
        c0 = 2 * c0 * c0 - 1
    return c0, c1, c2, c3


def step(mu, r, v, dt):
    root, r0 = mu.sqrt(), norm(r)
    sigma, alpha = dot(r, v) / root, TWO / r0 - dot(v, v) / mu
    if alpha > 0:
        period = 2 * PI / (mu * alpha**3).sqrt()
        dt -= period * (dt / period).to_integral_value()
    goal = root * dt

    def at(x):
        c0, c1, c2, c3 = stumpff(alpha * x * x)
        time = x * (r0 * c1 + x * (sigma * c2 + x * c3))
        return time - goal, r0 * c0 + x * (sigma * c1 + x * c2), c1, c2, c3

    x = ZERO
    if goal != 0:
        # Two ends that hold the answer between them, then Newton's method, halving where it leaves them.
        sign = 1 if goal > 0 else -1
        far = min(r0.sqrt(), ONE / abs(alpha).sqrt() if alpha else r0) / 2**20
        while at(sign * far)[0] * sign < 0:
            far *= 2
        low, high = sorted((ZERO, sign * far))
        x = (low + high) / 2
        for _ in range(2000):
            off, slope = at(x)[:2]
            if off > 0:
                high = x
            else:
                low = x
            new = x - off / slope if slope > 0 else low
            if not low < new < high:
                new = (low + high) / 2
            if abs(new - x) <= abs(x) * D(10) ** -62:
                x = new
                break
            x = new
    _, rr, c1, c2, c3 = at(x)
    f, g = ONE - x * x * c2 / r0, dt - x**3 * c3 / root
    df, dg = -root * x * c1 / (rr * r0), ONE - x * x * c2 / rr
    return [f * a + g * b for a, b in zip(r, v)], [df * a + dg * b for a, b in zip(r, v)]


def truth(numbers):
    exact = [D(x) for x in numbers]
    go = lambda n: step(n[0], n[1:4], n[4:7], n[7])
    r, v = go(exact)
    nudge, shake = D(10) ** -30, D(2) ** -53
    dr = dv = ZERO
    for i, x in enumerate(exact):
        if x == 0:
            continue
        other = list(exact)
        other[i] = x * (1 + nudge)
        r2, v2 = go(other)
        dr += norm([a - b for a, b in zip(r, r2)]) / nudge * shake
        dv += norm([a - b for a, b in zip(v, v2)]) / nudge * shake
    return r, v, dr, dv


rng = random.Random(0xA57E)


def turn():
    """Three axes square to each other, in any direction."""
    def one():
        while True:
            a = [D(rng.uniform(-1, 1)) for _ in range(3)]
            n = norm(a)
            if D("0.1") < n < 1:
                return [x / n for x in a]
    a, b = one(), one()
    b = [y - dot(a, b) * x for x, y in zip(a, b)]
    n = norm(b)
    return a, [x / n for x in b]


def line(mu, r, v, dt):
    numbers = [float(x) for x in (mu, *r, *v, dt)]
    r, v, dr, dv = truth(numbers)
    out = [repr(x) for x in numbers] + ["%.17e" % x for x in (*r, *v)] + ["%.3e" % x for x in (dr, dv)]
    print(" ".join(out))


def shape(mu, low, gap, t, times, tilt=True):
    """An orbit with its lowest point at `low` and eccentricity 1 - `gap`, taken up `t` seconds after that point."""
    p, q = turn() if tilt else ([ONE, ZERO, ZERO], [ZERO, ONE, ZERO])
    mu, low, gap = D(mu), D(low), D(gap)
    speed = (mu * (2 - gap) / low).sqrt()
    r, v = step(mu, [low * x for x in p], [speed * x for x in q], D(t))
    for dt in times:
        line(mu, r, v, dt)


def straight(mu, far, share, times, tilt=True):
    """A fall or rise along a straight line at this share of the speed of escape."""
    p, _ = turn() if tilt else ([ONE, ZERO, ZERO], None)
    mu, far = D(mu), D(far)
    speed = D(share) * (2 * mu / far).sqrt()
    for dt in times:
        line(mu, [far * x for x in p], [speed * x for x in p], dt)


# Synthetic gravitational parameters: mu = radius * circular_speed**2 in SI units.
MEDIUM_MU, LARGE_MU, SMALL_MU = 9e5 * 2600**2, 7e9 * 15200**2, 3e4 * 250**2
for gap in ["1e-2", "3e-3", "1e-4", "1e-6", "1e-8", "5e-10", "1e-11", "1e-13", "1e-15", "0"]:
    for sign in ["", "-"]:
        for mu, low, unit in [(MEDIUM_MU, 9e5, 1e3), (LARGE_MU, 7e9, 2e6)]:
            shape(mu, low, D(sign + gap), 0, [0, 0.3 * unit, 400 * unit])
            shape(mu, low, D(sign + gap), 60 * unit, [0, unit, -59.5 * unit, -300 * unit])
# Bound orbits taken up at their highest point.
for gap in ["1e-2", "1e-3", "1e-5", "1e-7", "5e-10"]:
    a = D(9e5) / D(gap)
    half = PI * (a**3 / D(MEDIUM_MU)).sqrt()
    shape(MEDIUM_MU, 9e5, gap, half, [0, 1e3, float(half) * 0.9])
# Hardly any speed sideways: the lowest point lies deep inside the world.
for low in [1e3, 1.0, 1e-3, 1e-9]:
    a = D(5e6)
    half = PI * (a**3 / D(MEDIUM_MU)).sqrt()
    shape(MEDIUM_MU, low, D(low) / a, half * D("0.8"), [0, 50, -2000, float(half) * 0.17])
for share in [0, 0.3, -0.3, 0.99, -0.9, 1, 1.00001, 1.4, -1.4, 30]:
    straight(MEDIUM_MU, 1.1e6, share, [0, 20, 1e5], tilt=False)
    straight(MEDIUM_MU, 1.3e6, share, [0, 20, 1e5])
# Ordinary ones, on both sides of where the two forms meet.
for gap in ["1", "0.9", "0.5", "0.1", "0.03", "0.0201", "0.0199", "-0.0199", "-0.0201", "-0.03", "-0.1", "-0.5", "-3", "-50"]:
    for mu, low, unit in [(MEDIUM_MU, 9e5, 1e3), (SMALL_MU, 3e4, 1e3)]:
        shape(mu, low, gap, 0, [0, 0.7 * unit, 90 * unit])
        shape(mu, low, gap, 5 * unit, [0, unit, -4.9 * unit, 300 * unit])
# Very fast, very far.
for speed in [1e5, 1e6, 1e7]:
    p, q = turn()
    for off in [0, 1e-6, 1e-3, 1]:
        v = [D(speed) * (-x + D(off) * y) for x, y in zip(p, q)]
        r = [D(3e10) * x for x in p]
        for dt in [0, 1e3, 5e10 / speed]:
            line(MEDIUM_MU, r, v, dt)
