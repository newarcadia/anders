"""Fit editable cubic spans to sampled animation channels."""
from dataclasses import dataclass
from bisect import bisect_left, bisect_right
from functools import lru_cache
import math
import struct

from ..errors import UgxError

__all__ = ('BezierSpan', 'bezier_value', 'float32_curve_error', 'fit_bezier_steps',
           'bezier_granny_controls', 'write_bezier_granny_controls')


@dataclass(frozen=True)
class BezierSpan:
    start: float
    end: float
    controls: tuple
    end_value: tuple = ()


def bezier_value(controls, ratio, *, vectorized=False):
    inverse = 1 - ratio
    weights = (inverse**3, 3*inverse*inverse*ratio, 3*inverse*ratio*ratio, ratio**3)
    a, b, c, d = weights
    if vectorized:
        w, x, y, z = controls
        return tuple((0.+a*w+b*x+c*y+d*z).tolist())
    return tuple(0.+a*w+b*x+c*y+d*z for w, x, y, z in zip(*controls))


def float32_curve_error(left, right):
    maximum = 0.0
    for a, b in zip(left, right):
        difference = abs(a-b)
        if difference <= maximum:
            continue
        if not math.isfinite(a) or not math.isfinite(b):
            return math.inf
        # Native transforms and Blender channels round to float32. Refining
        # below one representable step cannot remove that quantization noise.
        magnitude = max(abs(a), abs(b))
        exponent = math.frexp(magnitude)[1] - 24
        spacing = math.ldexp(1.0, max(-149, exponent))
        maximum = max(maximum, difference-spacing)
    return maximum


def align_quaternions(value, reference, offsets, end=None, ratio=0.):
    """Align only quaternion channels, allocating a copy only for a sign flip."""
    if not offsets:
        return tuple(value)
    result = value
    inverse = 1-ratio
    for offset in offsets:
        q = result[offset:offset+4]
        r = reference[offset:offset+4]
        if end is not None:
            tail = end[offset:offset+4]
            if q == r == tail:
                continue
            r = tuple(inverse*x+ratio*y for x, y in zip(r, tail))
        elif q == r:
            continue
        if sum((q[0]*r[0], q[1]*r[1], q[2]*r[2], q[3]*r[3])) < 0:
            if result is value:
                result = list(value)
            result[offset:offset+4] = [-v for v in q]
    return tuple(result)


def fit_bezier_steps(times, sample, error=None, quaternion_offsets=(), tolerance=1e-5, max_depth=20,
                     check_times=(), sample_left=None, native_clock=False):
    if error is None:
        error = lambda left, right: max(abs(a-b) for a, b in zip(left, right))
    times = sorted({struct.unpack('<f', struct.pack('<f', time))[0] for time in times}) if native_clock else sorted(set(times))
    # Small clock values can need more subdivisions to reach adjacent float32
    # samples than the continuous fitter's ordinary refinement limit allows.
    if native_clock:
        max_depth = max(max_depth, 32)
    check_times = sorted(set(check_times))
    if len(times) < 2:
        return
    # The subdivision stack owns its endpoints. Only nearby probes are
    # reused; a long action must not retain a full pose at every probe.
    @lru_cache(maxsize=16)
    def sampled(time):
        values = tuple(sample(time))
        if not all(map(math.isfinite, values)):
            raise UgxError(f'Animation contains a non-finite transform at {time:.9g} seconds.')
        return values
    left = sampled(times[0])
    # Large coupled rigs fit hundreds of scalars on the same native clock.
    # Keep the scalar path for short tracks and the original operation order.
    bulk = native_clock and len(left) >= 256
    if bulk:
        import numpy as np
    previous = left
    for start, end in zip(times, times[1:]):
        after = align_quaternions(sampled(end), left, quaternion_offsets)
        before = sample_left(end) if sample_left is not None else None
        right = align_quaternions(tuple(before), left, quaternion_offsets) if before is not None else after
        if before is not None and not all(map(math.isfinite, right)):
            raise UgxError(f'Animation contains a non-finite left limit at {end:.9g} seconds.')
        pending = [(start, end, left, right, 0)]
        while pending:
            a, b, p0, p3, depth = pending.pop()
            # Refinement can cross the quaternion hemisphere chosen for the
            # original span. Keep both child endpoints on the continuous branch.
            p0 = align_quaternions(p0, previous, quaternion_offsets)
            p3 = align_quaternions(p3, p0, quaternion_offsets)
            width = b-a
            def at(ratio, time=None):
                value = sampled(a+width*ratio if time is None else time)
                return align_quaternions(value, p0, quaternion_offsets, p3, ratio)
            atomic = native_clock and (
                struct.unpack('<I', struct.pack('<f', b))[0] -
                struct.unpack('<I', struct.pack('<f', a))[0] <= 1)
            vectors = None
            if atomic:
                p1 = tuple((2*x+y)/3 for x, y in zip(p0, p3))
                p2 = tuple((x+2*y)/3 for x, y in zip(p0, p3))
            elif native_clock:
                interior = sorted({struct.unpack('<f', struct.pack('<f', a+width*ratio))[0]
                                   for ratio in (1/3, 2/3)}-{a, b})
                rows = []
                for time in interior:
                    ratio = (time-a)/width
                    inverse = 1-ratio
                    start_weight, end_weight = inverse**3, ratio**3
                    values = at(ratio, time)
                    if bulk and len(interior) == 2:
                        if vectors is None:
                            vectors = np.asarray(p0, dtype=np.float64), np.asarray(p3, dtype=np.float64)
                        residual = np.asarray(values, dtype=np.float64)-start_weight*vectors[0]-end_weight*vectors[1]
                    else:
                        residual = tuple(value-start_weight*x-end_weight*y
                                         for value, x, y in zip(values, p0, p3))
                    rows.append((3*inverse*inverse*ratio, 3*inverse*ratio*ratio, residual))
                if len(rows) == 2:
                    a1, b1, v1 = rows[0]
                    a2, b2, v2 = rows[1]
                    determinant = a1*b2-a2*b1
                    if vectors is not None:
                        first = (v1*b2-v2*b1)/determinant
                        second = (v2*a1-v1*a2)/determinant
                        vectors = vectors[0], first, second, vectors[1]
                        p1, p2 = tuple(first.tolist()), tuple(second.tolist())
                    else:
                        p1 = tuple((x*b2-y*b1)/determinant for x, y in zip(v1, v2))
                        p2 = tuple((y*a1-x*a2)/determinant for x, y in zip(v1, v2))
                else:
                    # Two-tick intervals have only one interior native sample.
                    # Fit that sample without evaluating invented clock values.
                    a1, b1, values = rows[0]
                    linear1 = tuple((2*x+y)/3 for x, y in zip(p0, p3))
                    linear2 = tuple((x+2*y)/3 for x, y in zip(p0, p3))
                    correction = tuple((value-a1*x-b1*y)/(a1+b1)
                                       for value, x, y in zip(values, linear1, linear2))
                    p1 = tuple(value+delta for value, delta in zip(linear1, correction))
                    p2 = tuple(value+delta for value, delta in zip(linear2, correction))
            else:
                first, second = at(1/3), at(2/3)
                p1 = tuple(3*x-1.5*y-5*z/6+w/3 for x, y, z, w in zip(first, second, p0, p3))
                p2 = tuple(3*y-1.5*x+z/3-5*w/6 for x, y, z, w in zip(first, second, p0, p3))
            controls = (p0, p1, p2, p3)
            ratios = [.1464466094067262, .5, .8535533905932737]
            ratios.extend((time-a)/width for time in check_times[bisect_right(check_times, a):bisect_left(check_times, b)])
            probes = []
            for ratio in dict.fromkeys(ratios):
                if native_clock:
                    time = struct.unpack('<f', struct.pack('<f', a+width*ratio))[0]
                    # Adjacent native clocks have no intermediate sample. A
                    # Blender jump between them does not need a smooth fit.
                    if not a < time < b:
                        continue
                    ratio = (time-a)/width
                probes.append((ratio, at(ratio, time) if native_clock else at(ratio)))
            deviation = max((error(value, bezier_value(vectors or controls, ratio, vectorized=vectors is not None))
                             for ratio, value in probes), default=0.)
            if deviation <= tolerance:
                endpoint = align_quaternions(after, p3, quaternion_offsets) if b == end and error(after, p3) > 1e-12 else ()
                previous = endpoint or p3
                yield BezierSpan(a, b, controls, endpoint)
            else:
                middle = a+width*.5
                if native_clock:
                    # Bisect representable clocks, rather than their durations.
                    # Near zero, arithmetic halving can exhaust the depth limit
                    # while many native samples still straddle a discontinuity.
                    first = struct.unpack('<I', struct.pack('<f', a))[0]
                    last = struct.unpack('<I', struct.pack('<f', b))[0]
                    middle = struct.unpack('<f', struct.pack('<I', (first+last)//2))[0]
                if depth >= max_depth or middle in (a, b):
                    raise UgxError(f'Animation curve cannot meet {tolerance:g} transform precision between {a:.9g} and {b:.9g} seconds (error {deviation:g}).')
                pm = at((middle-a)/width, middle) if native_clock else at(.5)
                pending.append((middle, b, pm, p3, depth+1))
                pending.append((a, middle, p0, pm, depth+1))
                yield None
        left = align_quaternions(after, previous, quaternion_offsets)


def native_bezier_steps(times, sample, error):
    import numpy as np

    times = np.asarray(times)
    if len(times) < 2:
        return
    starts, ends = times[:-1], times[1:]
    widths = ends-starts
    sample_times, inverse = np.unique(np.concatenate((starts, starts+widths/3, starts+2*widths/3, ends)), return_inverse=True)
    values = sample(sample_times)[inverse]
    before = sample(ends, True)
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(before)):
        raise UgxError('Animation contains a non-finite transform.')
    left, first, second, after = np.split(values, 4)
    # Rigid basis conversion is affine in the native channels. Each native
    # interval has degree at most three, so these controls reproduce it exactly.
    p1 = 3*first-1.5*second-5*left/6+before/3
    p2 = 3*second-1.5*first+left/3-5*before/6
    controls = np.stack((left, p1, p2, before), axis=1)
    jumps = error(after, before) > 1e-12
    previous = left[0, 3:7]
    for index, (start, end) in enumerate(zip(starts, ends)):
        points = controls[index].copy()
        if np.dot(points[0, 3:7], previous) < 0:
            points[:, 3:7] *= -1
        post = after[index].copy()
        if np.dot(post[3:7], points[-1, 3:7]) < 0:
            post[3:7] *= -1
        previous = post[3:7] if jumps[index] else points[-1, 3:7]
        yield BezierSpan(float(start), float(end), tuple(map(tuple, points.tolist())),
            tuple(post.tolist()) if jumps[index] else ())


def fit_native_candidate_steps(times, candidate, sample, error, check_times=(), breaks=(), tolerance=1e-5,
                               *, native_times=None):
    import numpy as np

    spans = list(native_bezier_steps(times, candidate, error))
    if not spans:
        return
    owners, probes, ratios = [], [], []
    check_times = sorted(set(check_times))
    for index, span in enumerate(spans):
        values = [span.start, span.end]
        values.extend(span.start+(span.end-span.start)*ratio for ratio in (.1464466094067262, .5, .8535533905932737))
        values.extend(check_times[bisect_right(check_times, span.start):bisect_left(check_times, span.end)])
        values = sorted(set(values))
        owners.extend([index]*len(values))
        probes.extend(values)
        ratios.extend((value-span.start)/(span.end-span.start) for value in values)
    owners, ratios = np.asarray(owners), np.asarray(ratios)
    unique, inverse = np.unique(probes, return_inverse=True)
    expected = sample(unique)[inverse]
    controls = np.asarray([span.controls for span in spans])
    weights = np.stack(((1-ratios)**3, 3*(1-ratios)**2*ratios, 3*(1-ratios)*ratios**2, ratios**3), axis=1)
    actual = np.sum(weights[:, :, None]*controls[owners], axis=1)
    for index, span in enumerate(spans):
        if span.end_value:
            actual[(owners == index) & (ratios == 1)] = span.end_value
    deviations = error(sample(np.asarray(times[1:]), True), controls[:, -1])
    np.maximum.at(deviations, owners, error(expected, actual))
    accepted = []
    index = 0
    while index < len(spans):
        if deviations[index] <= tolerance:
            accepted.append(spans[index])
            index += 1
        else:
            first = index
            while index < len(spans) and deviations[index] > tolerance:
                index += 1
            # Restore tight native knots only inside this rejected run. Using
            # the full track here would duplicate the accepted neighbouring spans.
            knots = None
            if native_times is not None:
                low = bisect_right(native_times, times[first])
                high = bisect_left(native_times, times[index])
                knots = native_times[low:high]
            for span in fit_bezier_batch_steps(times[first:index+1], sample, error, check_times, breaks, tolerance,
                                               native_times=knots):
                if span is not None:
                    accepted.append(span)
                yield None
    previous = accepted[0].controls[0]
    for span in accepted:
        points = span.controls
        if sum(a*b for a, b in zip(points[0][3:7], previous[3:7])) < 0:
            points = tuple(point[:3]+tuple(-value for value in point[3:7])+point[7:] for point in points)
        post = align_quaternions(span.end_value, points[-1], (3,)) if span.end_value else ()
        previous = post or points[-1]
        yield BezierSpan(span.start, span.end, points, post)


class _BatchPrecisionError(UgxError):
    pass


def fit_bezier_batch_steps(times, sample, error, check_times=(), breaks=(), tolerance=1e-5, max_depth=20,
                           *, native_times=None):
    # Blender merges closely spaced keys. Try its editable grid first, then
    # retain the native knots if a narrow transition cannot be fitted there.
    # No spans are emitted until the entire grid meets the same tolerance.
    try:
        yield from _fit_batch(times, sample, error, check_times, breaks, tolerance, max_depth)
        return
    except _BatchPrecisionError:
        if native_times is None:
            raise
        restored = sorted(set(times).union(native_times))
    # A quaternion spline can change hemisphere at a window boundary without
    # a repeated knot. Check both sides of each restored knot on this one
    # retry, even when the editable grid already contained all native times.
    yield from _fit_batch(restored, sample, error, check_times, restored, tolerance, max_depth)


def _native_tick_spans(start, end, left, right, post, sample, align):
    # At the subdivision limit a step can occupy less than one float32
    # clock tick. Interpolate through every representable interior clock,
    # not fractions of a tick the native player can never evaluate.
    import numpy as np

    first, last = np.asarray([start, end], dtype=np.float32).view(np.uint32)
    if start < 0 or end <= start or not 0 <= int(last) - int(first) <= 2:
        return None
    clocks = np.arange(int(first), int(last)+1, dtype=np.uint32).view(np.float32).astype(float)
    clocks = clocks[(clocks > start) & (clocks < end)]
    values = sample(clocks) if len(clocks) else ()
    spans = []
    for stop, value in [*zip(clocks, values), (end, right)]:
        value = align(value[None, :], left[None, :])[0]
        controls = np.stack((left, (2*left+value)/3, (left+2*value)/3, value))
        spans.append((start, stop, controls, post if stop == end else ()))
        left, start = value, stop
    return spans


def _fit_batch(times, sample, error, check_times, breaks, tolerance, max_depth):
    import numpy as np

    times = np.asarray(sorted(set(times)))
    if len(times) < 2:
        return

    def sampled(values, left_limit=False):
        unique, inverse = np.unique(values, return_inverse=True)
        result = sample(unique, left_limit)[inverse]
        if not np.all(np.isfinite(result)):
            raise UgxError('Animation contains a non-finite transform.')
        return result

    def aligned(values, reference):
        values = values.copy()
        flip = np.sum(values[:, 3:7]*reference[:, 3:7], axis=1) < 0
        values[flip, 3:7] *= -1
        return values

    endpoints = sampled(times)
    for index in range(1, len(endpoints)):
        if np.dot(endpoints[index, 3:7], endpoints[index-1, 3:7]) < 0:
            endpoints[index, 3:7] *= -1
    p0, after = endpoints[:-1], endpoints[1:]
    p3 = after.copy()
    discontinuities = np.isin(times[1:], list(breaks))
    if np.any(discontinuities):
        p3[discontinuities] = aligned(sampled(times[1:][discontinuities], True), p0[discontinuities])
    jumps = error(after, p3) > 1e-12
    pending = [(a, b, left, right, post if jump else (), 0)
        for a, b, left, right, post, jump in zip(times[:-1], times[1:], p0, p3, after, jumps)]
    accepted = []
    check_times = np.asarray(sorted(set(check_times)))
    while pending:
        starts = np.array([row[0] for row in pending])
        ends = np.array([row[1] for row in pending])
        left = np.array([row[2] for row in pending])
        right = aligned(np.array([row[3] for row in pending]), left)
        widths = ends-starts
        standard = (.1464466094067262, .5, .8535533905932737)
        first_check = np.searchsorted(check_times, starts, side='right')
        last_check = np.searchsorted(check_times, ends)
        if np.any(last_check > first_check):
            owners, ratios = [], []
            for index, (lo, hi) in enumerate(zip(first_check, last_check)):
                ratios.extend(standard)
                ratios.extend((check_times[lo:hi]-starts[index])/widths[index])
                owners.extend([index]*(len(standard)+max(0, hi-lo)))
            owners, ratios = np.asarray(owners), np.asarray(ratios)
        else:
            owners = np.repeat(np.arange(len(pending)), len(standard))
            ratios = np.tile(standard, len(pending))
        probes = starts[owners]+widths[owners]*ratios
        values = sampled(np.concatenate((starts+widths/3, starts+2*widths/3, probes)))
        first = aligned(values[:len(pending)], (2*left+right)/3)
        second = aligned(values[len(pending):2*len(pending)], (left+2*right)/3)
        p1 = 3*first-1.5*second-5*left/6+right/3
        p2 = 3*second-1.5*first+left/3-5*right/6
        controls = np.stack((left, p1, p2, right), axis=1)
        reference = (1-ratios[:, None])*left[owners]+ratios[:, None]*right[owners]
        actual = aligned(values[2*len(pending):], reference)
        weights = np.stack(((1-ratios)**3, 3*(1-ratios)**2*ratios,
            3*(1-ratios)*ratios**2, ratios**3), axis=1)
        predicted = np.sum(weights[:, :, None]*controls[owners], axis=1)
        deviations = np.zeros(len(pending))
        np.maximum.at(deviations, owners, error(actual, predicted))
        next_pending = []
        for index, row in enumerate(pending):
            a, b, left_value, right_value, post, depth = row
            right_value = right[index]
            if deviations[index] <= tolerance:
                accepted.append((a, b, controls[index], post))
                continue
            middle = (a+b)*.5
            if depth >= max_depth or middle in (a, b):
                if max_depth >= 20:
                    ticks = _native_tick_spans(a, b, left_value, right_value, post, sampled, aligned)
                    if ticks:
                        accepted.extend(ticks)
                        continue
                raise _BatchPrecisionError(f'Animation curve cannot meet {tolerance:g} transform precision between {a:.9g} and {b:.9g} seconds (error {deviations[index]:g}).')
            middle_value = actual[(owners == index) & (ratios == .5)][0]
            next_pending.append((a, middle, left_value, middle_value, (), depth+1))
            next_pending.append((middle, b, middle_value, right_value, post, depth+1))
        pending = next_pending
        yield None
    previous = endpoints[0]
    for start, end, values, endpoint in sorted(accepted, key=lambda item: item[0]):
        values = values.copy()
        if np.dot(values[0, 3:7], previous[3:7]) < 0:
            values[:, 3:7] *= -1
        post = aligned(np.array([endpoint]), values[-1:])[0] if len(endpoint) else ()
        previous = post if len(post) else values[-1]
        yield BezierSpan(float(start), float(end), tuple(map(tuple, values.tolist())), tuple(post.tolist()) if len(post) else ())


def bezier_granny_controls(spans):
    knots, controls = [], []
    write_bezier_granny_controls(spans, knots, controls.append)
    return knots, controls


def write_bezier_granny_controls(spans, knots, append_control):
    """Write accepted spans in order, holding back only the terminal span."""
    previous = None

    def write_span(span, end):
        nonlocal previous
        if previous is None:
            knots.extend([span.start]*3)
            append_control(span.controls[0])
        elif previous != span.controls[0]:
            knots.append(span.start)
            append_control(span.controls[0])
        for point in span.controls[1:]:
            append_control(point)
        knots.extend([end]*3)
        previous = span.controls[-1]

    last = None
    for span in spans:
        if span is None:
            continue
        if last is not None:
            write_span(last, last.end)
        last = span
    if last is None:
        return
    duration = struct.unpack('<f', struct.pack('<f', last.end))[0]
    bits = struct.unpack('<I', struct.pack('<f', duration))[0]
    before_end = struct.unpack('<f', struct.pack('<I', bits-1))[0]
    terminal_value = last.end_value or last.controls[-1]
    if before_end > last.start:
        write_span(last, before_end)
    else:
        if previous is None or last.start != before_end:
            raise UgxError('Animation timing is finer than native float32 precision at the final curve interval.')
        # The final fitted span already occupies the reserved marker interval.
        # Keep its endpoint states without trying to reserve a second interval.
        if previous != last.controls[0]:
            append_control(last.controls[0])
            knots.append(before_end)
    # Retain the authored endpoint as a real control before Granny's final
    # timing marker. A loop skips the marker and wraps to its first control.
    # The closing interval occupies one float32 time step, so it does not move
    # the authored curve at any intermediate native sample time.
    for _ in range(3):
        append_control(terminal_value)
    knots.append(duration)
