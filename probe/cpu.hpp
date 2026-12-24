#pragma once

/// \file
/// The probe's parts for the CPU.

#include "probe.hpp"

#include <boys/platform.hpp>

/// One function for each precision and family of options (cpu_options.cpp).
void RegisterFp64Family0(const probe::Work& work, std::vector<probe::Candidate>& candidates);
void RegisterFp64Family1(const probe::Work& work, std::vector<probe::Candidate>& candidates);
void RegisterFp64Family2(const probe::Work& work, std::vector<probe::Candidate>& candidates);
void RegisterFp32Family0(const probe::Work& work, std::vector<probe::Candidate>& candidates);
void RegisterFp32Family1(const probe::Work& work, std::vector<probe::Candidate>& candidates);
void RegisterFp32Family2(const probe::Work& work, std::vector<probe::Candidate>& candidates);

namespace probe {

/// Reads one value of every cache line in \p bytes of memory, as the rest of a program does between
/// two calls. What it reads pushes the library's tables out of the caches.
void ReadOtherData(std::size_t bytes);

/// The instructions cpu_options.cpp is compiled for.
const char* CompiledFor();

} // namespace probe
