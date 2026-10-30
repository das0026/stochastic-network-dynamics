#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <string>

inline bool parse_da_diagnostics(const std::string& value) {
    if (value == "0") return false;
    if (value == "1") return true;
    throw std::invalid_argument("--da-diagnostics requires 0 or 1");
}

struct DaDiagnostics {
    std::uint64_t observations{0};
    long double utilization_sum{0.0L};
    long double expected_attempts_sum{0.0L};
    double minimum_utilization{std::numeric_limits<double>::quiet_NaN()};
    std::uint64_t updates{0};
    std::uint64_t bin_adjustments{0};
    std::uint64_t last_update_adjustments{0};
    std::uint64_t max_update_adjustments{0};

    void observe(double utilization) {
        minimum_utilization = observations == 0 ? utilization : std::min(minimum_utilization, utilization);
        ++observations;
        utilization_sum += utilization;
        expected_attempts_sum += utilization > 0.0 ? 1.0 / utilization
                                                  : std::numeric_limits<double>::infinity();
    }

    void record_update() {
        ++updates;
        last_update_adjustments = 0;
    }

    void record_adjustment() {
        ++bin_adjustments;
        ++last_update_adjustments;
        max_update_adjustments = std::max(max_update_adjustments, last_update_adjustments);
    }

    double mean_utilization() const {
        return observations > 0 ? static_cast<double>(utilization_sum / observations)
                                : std::numeric_limits<double>::quiet_NaN();
    }

    double mean_expected_attempts() const {
        return observations > 0 ? static_cast<double>(expected_attempts_sum / observations)
                                : std::numeric_limits<double>::quiet_NaN();
    }

    double mean_adjustments() const {
        return updates > 0 ? static_cast<double>(bin_adjustments) / updates
                           : std::numeric_limits<double>::quiet_NaN();
    }
};

inline void write_da_diagnostics_header(std::ostream& output) {
    output << "sampler,run,init_seed,sim_seed,da_utilization_observations,"
           << "da_utilization_mean,da_utilization_min,da_expected_attempts_mean,"
           << "da_updates,da_bin_adjustments,da_adjustments_per_update,da_max_adjustments_per_update,"
           << "sampling_time,update_time,runtime\n";
}

inline void write_da_diagnostics_row(std::ostream& output,
                                     std::size_t run,
                                     std::uint64_t init_seed,
                                     std::uint64_t sim_seed,
                                     const DaDiagnostics& diagnostics,
                                     double sampling_time,
                                     double update_time) {
    const auto flags = output.flags();
    const auto precision = output.precision();
    output << std::defaultfloat << std::setprecision(17)
           << "Alias," << run << ',' << init_seed << ',' << sim_seed << ','
           << diagnostics.observations << ',' << diagnostics.mean_utilization() << ','
           << diagnostics.minimum_utilization << ',' << diagnostics.mean_expected_attempts() << ','
           << diagnostics.updates << ',' << diagnostics.bin_adjustments << ','
           << diagnostics.mean_adjustments() << ',' << diagnostics.max_update_adjustments << ','
           << sampling_time << ',' << update_time << ',' << sampling_time + update_time << '\n';
    output.flags(flags);
    output.precision(precision);
}
