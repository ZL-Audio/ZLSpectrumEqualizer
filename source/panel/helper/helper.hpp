// Copyright (C) 2026 - zsliu98
// This file is part of ZLSpectrumEqualizer
//
// ZLSpectrumEqualizer is free software: you can redistribute it and/or modify it under the terms of the GNU Affero General Public License Version 3 as published by the Free Software Foundation.
//
// ZLSpectrumEqualizer is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU Affero General Public License for more details.
//
// You should have received a copy of the GNU Affero General Public License along with ZLSpectrumEqualizer. If not, see <https://www.gnu.org/licenses/>.

#pragma once

#include "path_minimizer.hpp"
#include "gradient_minimizer.hpp"
#include "atomic_bound.hpp"
#include "panel_constants.hpp"
#include "refresh_handler.hpp"
#include "juce_parameter_value.hpp"
#include "combobox_helper.hpp"
#include "band_helper.hpp"
#include "freq_helper.hpp"
#include "../../chore/thread/tri_buffer.hpp"

namespace zlpanel {
    using zlchore::thread::TriBuffer;
}
