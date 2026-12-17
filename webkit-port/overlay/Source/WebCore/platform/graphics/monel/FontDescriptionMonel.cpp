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
#include "FontCascadeDescription.h"

// effectiveFamilyCount() and effectiveFamilyAt() are provided by FontDescriptionHarfBuzz.cpp.
#if 0 && USE(CHERENKOV) && USE(FREETYPE)

namespace WebCore {

unsigned FontCascadeDescription::effectiveFamilyCount() const
{
    return familyCount();
}

FontFamilySpecification FontCascadeDescription::effectiveFamilyAt(unsigned index) const
{
    return familyAt(index);
}

} // namespace WebCore

#endif // USE(CHERENKOV) && USE(FREETYPE)
