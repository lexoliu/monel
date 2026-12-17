/*
 * Copyright (C) 2026 Monel Project. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 * 1. Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 * "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES ARE DISCLAIMED.
 */

#include "config.h"
#include "PathMonel.h"

#if USE(CHERENKOV) && !USE(CG)

#include "AffineTransform.h"
#include "FloatRoundedRect.h"
#include "GraphicsContext.h"
#include "PathStream.h"
#include <cmath>
#include <limits>
#include <wtf/MathExtras.h>
#include <wtf/NeverDestroyed.h>
#include <wtf/TZoneMallocInlines.h>

namespace WebCore {

WTF_MAKE_TZONE_ALLOCATED_IMPL(PathMonel);

static constexpr float circleControlPointFactor = 0.5522847498307933f;

Ref<PathMonel> PathMonel::create(std::span<const PathSegment> segments)
{
    Ref path = adoptRef(*new PathMonel());
    for (const auto& segment : segments)
        path->addSegment(segment);
    return path;
}

PlatformPathPtr PathMonel::emptyPlatformPath()
{
    static NeverDestroyed<Ref<PathMonel>> emptyPath = PathMonel::create();
    return emptyPath.get().ptr();
}

PathMonel::PathMonel(Vector<PathSegment>&& segments)
    : m_segments(WTF::move(segments))
{
    for (const auto& segment : m_segments) {
        if (auto* move = std::get_if<PathMoveTo>(&segment.data())) {
            m_subpathStart = move->point;
            m_currentPoint = move->point;
            m_hasCurrentPoint = true;
        } else if (auto* line = std::get_if<PathLineTo>(&segment.data())) {
            m_currentPoint = line->point;
            m_hasCurrentPoint = true;
        } else if (auto* quad = std::get_if<PathQuadCurveTo>(&segment.data())) {
            m_currentPoint = quad->endPoint;
            m_hasCurrentPoint = true;
        } else if (auto* cubic = std::get_if<PathBezierCurveTo>(&segment.data())) {
            m_currentPoint = cubic->endPoint;
            m_hasCurrentPoint = true;
        } else if (std::holds_alternative<PathCloseSubpath>(segment.data())) {
            m_currentPoint = m_subpathStart;
        }
    }
}

void PathMonel::addPath(const PathMonel& other, const AffineTransform& transform)
{
    other.applyElements([&](const PathElement& element) {
        switch (element.type) {
        case PathElement::Type::MoveToPoint:
            add(PathMoveTo { transform.mapPoint(element.points[0]) });
            break;
        case PathElement::Type::AddLineToPoint:
            add(PathLineTo { transform.mapPoint(element.points[0]) });
            break;
        case PathElement::Type::AddQuadCurveToPoint:
            add(PathQuadCurveTo { transform.mapPoint(element.points[0]), transform.mapPoint(element.points[1]) });
            break;
        case PathElement::Type::AddCurveToPoint:
            add(PathBezierCurveTo { transform.mapPoint(element.points[0]), transform.mapPoint(element.points[1]), transform.mapPoint(element.points[2]) });
            break;
        case PathElement::Type::CloseSubpath:
            add(PathCloseSubpath { });
            break;
        }
    });
}

bool PathMonel::definitelyEqual(const PathImpl& otherImpl) const
{
    if (&otherImpl == this)
        return true;

    RefPtr other = dynamicDowncast<PathMonel>(otherImpl);
    if (!other)
        return false;

    return m_segments == other->m_segments;
}

Ref<PathImpl> PathMonel::copy() const
{
    Vector<PathSegment> copied = m_segments;
    return adoptRef(*new PathMonel(WTF::move(copied)));
}

void PathMonel::add(PathMoveTo moveTo)
{
    m_segments.append(PathSegment { moveTo });
    m_subpathStart = moveTo.point;
    m_currentPoint = moveTo.point;
    m_hasCurrentPoint = true;
}

void PathMonel::add(PathLineTo lineTo)
{
    if (!m_hasCurrentPoint)
        add(PathMoveTo { lineTo.point });
    m_segments.append(PathSegment { lineTo });
    m_currentPoint = lineTo.point;
    m_hasCurrentPoint = true;
}

void PathMonel::add(PathQuadCurveTo quadTo)
{
    if (!m_hasCurrentPoint)
        add(PathMoveTo { quadTo.controlPoint });
    m_segments.append(PathSegment { quadTo });
    m_currentPoint = quadTo.endPoint;
    m_hasCurrentPoint = true;
}

void PathMonel::add(PathBezierCurveTo bezierTo)
{
    if (!m_hasCurrentPoint)
        add(PathMoveTo { bezierTo.controlPoint1 });
    m_segments.append(PathSegment { bezierTo });
    m_currentPoint = bezierTo.endPoint;
    m_hasCurrentPoint = true;
}

void PathMonel::add(PathArcTo arcTo)
{
    if (!m_hasCurrentPoint) {
        add(PathMoveTo { arcTo.controlPoint1 });
        return;
    }

    FloatPoint p0 = m_currentPoint;
    FloatPoint p1 = arcTo.controlPoint1;
    FloatPoint p2 = arcTo.controlPoint2;
    float radius = arcTo.radius;

    FloatSize v1 = p0 - p1;
    FloatSize v2 = p2 - p1;
    float len1 = std::hypot(v1.width(), v1.height());
    float len2 = std::hypot(v2.width(), v2.height());
    if (radius <= 0 || len1 == 0 || len2 == 0) {
        add(PathLineTo { p1 });
        return;
    }

    FloatSize u1 { v1.width() / len1, v1.height() / len1 };
    FloatSize u2 { v2.width() / len2, v2.height() / len2 };
    float cross = u1.width() * u2.height() - u1.height() * u2.width();
    if (std::abs(cross) < 1e-6f) {
        add(PathLineTo { p1 });
        return;
    }

    float dot = std::clamp(u1.width() * u2.width() + u1.height() * u2.height(), -1.0f, 1.0f);
    float angle = std::acos(dot);
    float tangentLength = radius / std::tan(angle * 0.5f);
    FloatPoint startTangent { p1.x() + u1.width() * tangentLength, p1.y() + u1.height() * tangentLength };
    FloatPoint endTangent { p1.x() + u2.width() * tangentLength, p1.y() + u2.height() * tangentLength };

    FloatSize perp { -u1.height(), u1.width() };
    if (cross < 0)
        perp = { u1.height(), -u1.width() };
    FloatPoint center { startTangent.x() + perp.width() * radius, startTangent.y() + perp.height() * radius };

    float startAngle = std::atan2(startTangent.y() - center.y(), startTangent.x() - center.x());
    float endAngle = std::atan2(endTangent.y() - center.y(), endTangent.x() - center.x());
    auto direction = cross > 0 ? RotationDirection::Counterclockwise : RotationDirection::Clockwise;

    add(PathLineTo { startTangent });
    appendEllipticalArc(center, radius, radius, 0, startAngle, endAngle, direction);
}

void PathMonel::appendEllipticalArc(const FloatPoint& center, float radiusX, float radiusY, float rotation, float startAngle, float endAngle, RotationDirection direction)
{
    if (radiusX <= 0 || radiusY <= 0)
        return;

    constexpr float pi = 3.14159265358979323846f;
    constexpr float twoPi = 2.0f * pi;
    constexpr float halfPi = 0.5f * pi;
    float sweep = endAngle - startAngle;
    if (direction == RotationDirection::Clockwise) {
        while (sweep < 0)
            sweep += twoPi;
        if (sweep > twoPi)
            sweep = std::fmod(sweep, twoPi);
        if (sweep == 0 && endAngle != startAngle)
            sweep = twoPi;
    } else {
        while (sweep > 0)
            sweep -= twoPi;
        if (sweep < -twoPi)
            sweep = std::fmod(sweep, twoPi);
        if (sweep == 0 && endAngle != startAngle)
            sweep = -twoPi;
    }

    float cosRot = std::cos(rotation);
    float sinRot = std::sin(rotation);
    auto pointAt = [&](float angle) -> FloatPoint {
        float lx = radiusX * std::cos(angle);
        float ly = radiusY * std::sin(angle);
        return {
            center.x() + lx * cosRot - ly * sinRot,
            center.y() + lx * sinRot + ly * cosRot
        };
    };
    auto tangentAt = [&](float angle) -> FloatSize {
        float dx = -radiusX * std::sin(angle);
        float dy = radiusY * std::cos(angle);
        return {
            dx * cosRot - dy * sinRot,
            dx * sinRot + dy * cosRot
        };
    };

    FloatPoint startPoint = pointAt(startAngle);
    if (!m_hasCurrentPoint)
        add(PathMoveTo { startPoint });
    else
        add(PathLineTo { startPoint });

    unsigned segments = std::max(1u, static_cast<unsigned>(std::ceil(std::abs(sweep) / halfPi)));
    float delta = sweep / static_cast<float>(segments);
    float alpha = (4.0f / 3.0f) * std::tan(delta * 0.25f);

    float theta = startAngle;
    for (unsigned i = 0; i < segments; ++i) {
        float nextTheta = theta + delta;
        FloatPoint p0 = pointAt(theta);
        FloatPoint p3 = pointAt(nextTheta);
        FloatSize t0 = tangentAt(theta);
        FloatSize t3 = tangentAt(nextTheta);
        FloatPoint c1 { p0.x() + alpha * t0.width(), p0.y() + alpha * t0.height() };
        FloatPoint c2 { p3.x() - alpha * t3.width(), p3.y() - alpha * t3.height() };
        add(PathBezierCurveTo { c1, c2, p3 });
        theta = nextTheta;
    }
}

void PathMonel::add(PathArc arc)
{
    appendEllipticalArc(arc.center, arc.radius, arc.radius, 0, arc.startAngle, arc.endAngle, arc.direction);
}

void PathMonel::add(PathClosedArc closedArc)
{
    add(closedArc.arc);
    add(PathCloseSubpath { });
}

void PathMonel::add(PathEllipse ellipse)
{
    appendEllipticalArc(ellipse.center, ellipse.radiusX, ellipse.radiusY, ellipse.rotation, ellipse.startAngle, ellipse.endAngle, ellipse.direction);
}

void PathMonel::add(PathEllipseInRect ellipseInRect)
{
    const auto& rect = ellipseInRect.rect;
    float cx = rect.x() + rect.width() * 0.5f;
    float cy = rect.y() + rect.height() * 0.5f;
    float rx = rect.width() * 0.5f;
    float ry = rect.height() * 0.5f;
    float ox = rx * circleControlPointFactor;
    float oy = ry * circleControlPointFactor;

    add(PathMoveTo { { cx + rx, cy } });
    add(PathBezierCurveTo { { cx + rx, cy + oy }, { cx + ox, cy + ry }, { cx, cy + ry } });
    add(PathBezierCurveTo { { cx - ox, cy + ry }, { cx - rx, cy + oy }, { cx - rx, cy } });
    add(PathBezierCurveTo { { cx - rx, cy - oy }, { cx - ox, cy - ry }, { cx, cy - ry } });
    add(PathBezierCurveTo { { cx + ox, cy - ry }, { cx + rx, cy - oy }, { cx + rx, cy } });
    add(PathCloseSubpath { });
}

void PathMonel::add(PathRect pathRect)
{
    const auto& r = pathRect.rect;
    add(PathMoveTo { { r.x(), r.y() } });
    add(PathLineTo { { r.maxX(), r.y() } });
    add(PathLineTo { { r.maxX(), r.maxY() } });
    add(PathLineTo { { r.x(), r.maxY() } });
    add(PathCloseSubpath { });
}

void PathMonel::add(PathRoundedRect roundedRect)
{
    for (const auto& segment : beziersForRoundedRect(roundedRect.roundedRect))
        addSegment(segment);
}

void PathMonel::add(PathContinuousRoundedRect roundedRect)
{
    FloatSize corner { roundedRect.cornerWidth, roundedRect.cornerHeight };
    for (const auto& segment : beziersForRoundedRect(FloatRoundedRect { roundedRect.rect, corner, corner, corner, corner }))
        addSegment(segment);
}

void PathMonel::add(PathCloseSubpath closeSubpath)
{
    m_segments.append(PathSegment { closeSubpath });
    if (m_hasCurrentPoint)
        m_currentPoint = m_subpathStart;
}

bool PathMonel::applyElements(const PathElementApplier& applier) const
{
    for (const auto& segment : m_segments) {
        WTF::switchOn(segment.data(),
            [&](const PathMoveTo& data) {
                applier({ PathElement::Type::MoveToPoint, { data.point } });
            },
            [&](const PathLineTo& data) {
                applier({ PathElement::Type::AddLineToPoint, { data.point } });
            },
            [&](const PathQuadCurveTo& data) {
                applier({ PathElement::Type::AddQuadCurveToPoint, { data.controlPoint, data.endPoint } });
            },
            [&](const PathBezierCurveTo& data) {
                applier({ PathElement::Type::AddCurveToPoint, { data.controlPoint1, data.controlPoint2, data.endPoint } });
            },
            [&](const PathCloseSubpath&) {
                applier({ PathElement::Type::CloseSubpath, { } });
            },
            [&](const auto&) {
                RELEASE_ASSERT_NOT_REACHED();
            });
    }
    return true;
}

bool PathMonel::transform(const AffineTransform& transform)
{
    if (transform.isIdentity())
        return true;

    for (auto& segment : m_segments) {
        WTF::switchOn(segment.data(),
            [&](PathMoveTo& data) { data.point = transform.mapPoint(data.point); },
            [&](PathLineTo& data) { data.point = transform.mapPoint(data.point); },
            [&](PathQuadCurveTo& data) {
                data.controlPoint = transform.mapPoint(data.controlPoint);
                data.endPoint = transform.mapPoint(data.endPoint);
            },
            [&](PathBezierCurveTo& data) {
                data.controlPoint1 = transform.mapPoint(data.controlPoint1);
                data.controlPoint2 = transform.mapPoint(data.controlPoint2);
                data.endPoint = transform.mapPoint(data.endPoint);
            },
            [&](PathCloseSubpath&) { },
            [&](auto&) { });
    }
    m_subpathStart = transform.mapPoint(m_subpathStart);
    m_currentPoint = transform.mapPoint(m_currentPoint);
    return true;
}

FloatPoint PathMonel::currentPoint() const
{
    return m_currentPoint;
}

static void flattenSegments(const Vector<PathSegment>& segments, const Function<void(FloatPoint, FloatPoint)>& onEdge)
{
    FloatPoint start;
    FloatPoint current;
    bool hasCurrent = false;

    auto emitLine = [&](FloatPoint a, FloatPoint b) {
        if (a != b)
            onEdge(a, b);
    };

    for (const auto& segment : segments) {
        WTF::switchOn(segment.data(),
            [&](const PathMoveTo& data) {
                start = data.point;
                current = data.point;
                hasCurrent = true;
            },
            [&](const PathLineTo& data) {
                if (hasCurrent)
                    emitLine(current, data.point);
                current = data.point;
                hasCurrent = true;
            },
            [&](const PathQuadCurveTo& data) {
                if (!hasCurrent) {
                    current = data.endPoint;
                    hasCurrent = true;
                    return;
                }
                constexpr unsigned steps = 16;
                FloatPoint prev = current;
                for (unsigned i = 1; i <= steps; ++i) {
                    float t = static_cast<float>(i) / steps;
                    float mt = 1.0f - t;
                    FloatPoint next {
                        mt * mt * current.x() + 2 * mt * t * data.controlPoint.x() + t * t * data.endPoint.x(),
                        mt * mt * current.y() + 2 * mt * t * data.controlPoint.y() + t * t * data.endPoint.y()
                    };
                    emitLine(prev, next);
                    prev = next;
                }
                current = data.endPoint;
            },
            [&](const PathBezierCurveTo& data) {
                if (!hasCurrent) {
                    current = data.endPoint;
                    hasCurrent = true;
                    return;
                }
                constexpr unsigned steps = 24;
                FloatPoint prev = current;
                for (unsigned i = 1; i <= steps; ++i) {
                    float t = static_cast<float>(i) / steps;
                    float mt = 1.0f - t;
                    FloatPoint next {
                        mt * mt * mt * current.x() + 3 * mt * mt * t * data.controlPoint1.x() + 3 * mt * t * t * data.controlPoint2.x() + t * t * t * data.endPoint.x(),
                        mt * mt * mt * current.y() + 3 * mt * mt * t * data.controlPoint1.y() + 3 * mt * t * t * data.controlPoint2.y() + t * t * t * data.endPoint.y()
                    };
                    emitLine(prev, next);
                    prev = next;
                }
                current = data.endPoint;
            },
            [&](const PathCloseSubpath&) {
                if (hasCurrent)
                    emitLine(current, start);
                current = start;
            },
            [&](const auto&) { });
    }
}

FloatRect PathMonel::fastBoundingRect() const
{
    if (m_segments.isEmpty())
        return { };

    float minX = std::numeric_limits<float>::infinity();
    float minY = std::numeric_limits<float>::infinity();
    float maxX = -std::numeric_limits<float>::infinity();
    float maxY = -std::numeric_limits<float>::infinity();
    auto include = [&](const FloatPoint& p) {
        minX = std::min(minX, p.x());
        minY = std::min(minY, p.y());
        maxX = std::max(maxX, p.x());
        maxY = std::max(maxY, p.y());
    };

    for (const auto& segment : m_segments) {
        WTF::switchOn(segment.data(),
            [&](const PathMoveTo& data) { include(data.point); },
            [&](const PathLineTo& data) { include(data.point); },
            [&](const PathQuadCurveTo& data) { include(data.controlPoint); include(data.endPoint); },
            [&](const PathBezierCurveTo& data) { include(data.controlPoint1); include(data.controlPoint2); include(data.endPoint); },
            [&](const auto&) { });
    }
    if (!std::isfinite(minX) || !std::isfinite(minY))
        return { };
    return FloatRect(minX, minY, maxX - minX, maxY - minY);
}

FloatRect PathMonel::boundingRect() const
{
    if (m_segments.isEmpty())
        return { };

    float minX = std::numeric_limits<float>::infinity();
    float minY = std::numeric_limits<float>::infinity();
    float maxX = -std::numeric_limits<float>::infinity();
    float maxY = -std::numeric_limits<float>::infinity();
    bool hasPoint = false;
    auto include = [&](const FloatPoint& p) {
        hasPoint = true;
        minX = std::min(minX, p.x());
        minY = std::min(minY, p.y());
        maxX = std::max(maxX, p.x());
        maxY = std::max(maxY, p.y());
    };

    flattenSegments(m_segments, [&](FloatPoint a, FloatPoint b) {
        include(a);
        include(b);
    });
    if (!hasPoint)
        return fastBoundingRect();
    return FloatRect(minX, minY, maxX - minX, maxY - minY);
}

bool PathMonel::contains(const FloatPoint& point, WindRule rule) const
{
    if (m_segments.isEmpty() || !fastBoundingRect().contains(point))
        return false;

    int winding = 0;
    flattenSegments(m_segments, [&](FloatPoint a, FloatPoint b) {
        if (a.y() <= point.y()) {
            if (b.y() > point.y()) {
                float cross = (b.x() - a.x()) * (point.y() - a.y()) - (point.x() - a.x()) * (b.y() - a.y());
                if (cross > 0)
                    ++winding;
            }
        } else if (b.y() <= point.y()) {
            float cross = (b.x() - a.x()) * (point.y() - a.y()) - (point.x() - a.x()) * (b.y() - a.y());
            if (cross < 0)
                --winding;
        }
    });

    return rule == WindRule::EvenOdd ? (std::abs(winding) % 2) == 1 : winding != 0;
}

bool PathMonel::strokeContains(const FloatPoint& point, NOESCAPE const Function<void(GraphicsContext&)>&) const
{
    constexpr float defaultHalfWidth = 1.0f;
    float maxDistSq = defaultHalfWidth * defaultHalfWidth;
    bool hit = false;
    flattenSegments(m_segments, [&](FloatPoint a, FloatPoint b) {
        if (hit)
            return;
        float dx = b.x() - a.x();
        float dy = b.y() - a.y();
        float lenSq = dx * dx + dy * dy;
        float t = lenSq > 0 ? std::clamp(((point.x() - a.x()) * dx + (point.y() - a.y()) * dy) / lenSq, 0.0f, 1.0f) : 0.0f;
        float px = a.x() + t * dx - point.x();
        float py = a.y() + t * dy - point.y();
        if (px * px + py * py <= maxDistSq)
            hit = true;
    });
    return hit;
}

FloatRect PathMonel::strokeBoundingRect(NOESCAPE const Function<void(GraphicsContext&)>&) const
{
    auto rect = boundingRect();
    rect.inflate(1.0f);
    return rect;
}

} // namespace WebCore

#endif // USE(CHERENKOV) && !USE(CG)
