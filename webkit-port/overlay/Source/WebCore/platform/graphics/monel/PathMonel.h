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

#pragma once

#if USE(CHERENKOV) && !USE(CG)

#include <WebCore/PathImpl.h>
#include <WebCore/PathSegment.h>
#include <WebCore/PlatformPath.h>
#include <WebCore/WindRule.h>
#include <wtf/Function.h>
#include <wtf/Vector.h>

namespace WebCore {

class GraphicsContext;

class PathMonel final : public PathImpl {
    WTF_MAKE_TZONE_ALLOCATED(PathMonel);
    WTF_OVERRIDE_DELETE_FOR_CHECKED_PTR(PathMonel);
public:
    WEBCORE_EXPORT static Ref<PathMonel> create(std::span<const PathSegment> = { });
    static PlatformPathPtr emptyPlatformPath();

    PlatformPathPtr platformPath() const LIFETIME_BOUND { return const_cast<PathMonel*>(this); }

    void addPath(const PathMonel&, const AffineTransform&);

    bool definitelyEqual(const PathImpl&) const final;
    Ref<PathImpl> copy() const final;

    void add(PathMoveTo) final;
    void add(PathLineTo) final;
    void add(PathQuadCurveTo) final;
    void add(PathBezierCurveTo) final;
    void add(PathArcTo) final;
    void add(PathArc) final;
    void add(PathClosedArc) final;
    void add(PathEllipse) final;
    void add(PathEllipseInRect) final;
    void add(PathRect) final;
    void add(PathRoundedRect) final;
    void add(PathContinuousRoundedRect) final;
    void add(PathCloseSubpath) final;

    bool applyElements(const PathElementApplier&) const final;
    bool transform(const AffineTransform&) final;

    bool contains(const FloatPoint&, WindRule) const;
    bool strokeContains(const FloatPoint&, NOESCAPE const Function<void(GraphicsContext&)>& strokeStyleApplier) const;
    FloatRect strokeBoundingRect(NOESCAPE const Function<void(GraphicsContext&)>& strokeStyleApplier) const;

private:
    PathMonel() = default;
    explicit PathMonel(Vector<PathSegment>&&);

    FloatPoint currentPoint() const final;
    FloatRect fastBoundingRect() const final;
    FloatRect boundingRect() const final;

    void appendEllipticalArc(const FloatPoint& center, float radiusX, float radiusY, float rotation, float startAngle, float endAngle, RotationDirection);

    Vector<PathSegment> m_segments;
    FloatPoint m_subpathStart;
    FloatPoint m_currentPoint;
    bool m_hasCurrentPoint { false };
};

} // namespace WebCore

SPECIALIZE_TYPE_TRAITS_BEGIN(WebCore::PathMonel)
    static bool isType(const WebCore::PathImpl& pathImpl) { return !pathImpl.isPathStream(); }
SPECIALIZE_TYPE_TRAITS_END()

#endif // USE(CHERENKOV) && !USE(CG)
