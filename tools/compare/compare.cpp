/// \file
/// Measures this library and others in the same loops on the CPU: the time for each argument and
/// the largest error. tools/compare_libraries.py compiles it together with the file compared.hpp
/// that it writes, and makes tables from what it prints. Every method is a type as in
/// boys/own_method.hpp, so all of them go through the same calls.

#include "compare.hpp"

#include <boys/accuracy.hpp>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>

namespace {

using namespace compare;
using Clock = std::chrono::steady_clock;

// The calls of a program, each with its order.
template <typename Method> void AddRunTime(const Work& work, std::vector<Row>& rows) {
    int highest = 0;

    for (const auto& call : work.calls)
    {
        highest = std::max(highest, call.second);
    }

    if (highest > HighestOrder<Method>())
    {
        return;
    }

    Out(work.x.size() * (boys::kMaxOrder + 1));
    rows.push_back({"all orders, one x",
                    -1,
                    &work,
                    Name<Method>(),
                    [&work] {
                        double* const out = Out(1);
                        std::size_t i = 0;

                        for (const auto& [end, order] : work.calls)
                        {
                            for (std::size_t at = 0; i < end; ++i, at += order + 1)
                            {
                                boys::AllOrders<Method>(order, work.x[i], out + at);
                            }
                        }
                    },
                    false});
    rows.push_back({"all orders, many x",
                    -1,
                    &work,
                    Name<Method>(),
                    [&work] {
                        std::size_t begin = 0;

                        for (const auto& [end, order] : work.calls)
                        {
                            boys::AllN<Method>(
                                order, work.x.data() + begin, Out(1), end - begin, ByOrder{});
                            begin = end;
                        }
                    },
                    !kHasAllN<Method>});
}

// As ErrorsAt, for the calls of a program.
template <typename Method> void ErrorsOf(const Work& work) {
    constexpr std::size_t kSeen = 20000;
    const std::size_t step = work.x.size() / kSeen + 1;
    double relative = 0.0;
    double absolute = 0.0;
    int order = 0;
    double at = 0.0;
    std::size_t begin = 0;

    for (const auto& [end, highest] : work.calls)
    {
        if (highest > HighestOrder<Method>())
        {
            return;
        }

        const std::size_t count = end - begin;
        std::vector<double> many(count * (highest + 1));
        boys::AllN<Method>(highest, work.x.data() + begin, many.data(), count, ByOrder{});

        for (std::size_t i = 0; i < count; ++i)
        {
            if ((begin + i) % step != 0)
            {
                continue;
            }

            const double x = work.x[begin + i];
            Exact exact;
            double one[boys::kMaxOrder + 1];
            boys::reference::AllOrders(x, exact.f);
            boys::AllOrders<Method>(highest, x, one);

            for (int n = 0; n <= highest; ++n)
            {
                for (const double value : {one[n], many[n * count + i]})
                {
                    double error = boys::reference::Error(value, exact.f[n]);
                    error = error >= 0.0 ? error : INFINITY; // not a number

                    if (exact.f[n].high > 0.0)
                    {
                        absolute = std::max(absolute, error * exact.f[n].high);
                    }

                    if (exact.f[n].high >= (std::numeric_limits<double>::min)() && error > relative)
                    {
                        relative = error;
                        order = n;
                        at = x;
                    }
                }
            }
        }

        begin = end;
    }

    std::printf("error;-1;%s;%s;%.3e;%.3e;%d;%.17g\n",
                work.name.c_str(),
                Name<Method>().c_str(),
                relative,
                absolute,
                order,
                at);
}

// The errors that the values of a method cause in integrals, and those of exact values rounded to
// double for comparison.
template <typename Method> void ErrorsOfIntegrals(bool rounded) {
    boys::accuracy::IntegralSettings settings;
    std::erase_if(settings.derivatives, [](int L) { return L > HighestOrder<Method>(); });

    for (const auto& part : boys::accuracy::OfIntegrals<Method, double>(settings).parts)
    {
        const auto line = [&](const std::string& name, double error) {
            std::printf("integral;%d;%g-%g;%s;%.3e\n",
                        part.derivatives,
                        part.range.from,
                        part.range.to,
                        name.c_str(),
                        error);
        };

        if (rounded)
        {
            line("exact values, rounded", part.rounded);
        }

        line(Name<Method>(), part.error);
    }
}

double NsPerArgument(const Row& row) {
    // So often that the clock's own steps do not count.
    int times = 1;
    double ns = 0.0;

    while (true)
    {
        const auto start = Clock::now();

        for (int i = 0; i < times; ++i)
        {
            row.run();
        }

        ns = std::chrono::duration<double, std::nano>(Clock::now() - start).count();

        if (ns > 2e4)
        {
            return ns / times / static_cast<double>(row.work->x.size());
        }

        times *= 2;
    }
}

// Every round runs every row once, in another sequence, so that a change of the clock speed meets
// all of them. The shortest time counts.
void Time(std::vector<Row>& rows, double seconds) {
    std::vector<Row*> sequence;

    for (Row& row : rows)
    {
        sequence.push_back(&row);
        NsPerArgument(row);
    }

    std::mt19937_64 random(1);
    const auto start = Clock::now();
    const auto passed = [&] { return std::chrono::duration<double>(Clock::now() - start).count(); };

    for (int round = 0; round < 6 || passed() < seconds; ++round)
    {
        std::shuffle(sequence.begin(), sequence.end(), random);

        for (Row* const row : sequence)
        {
            double& best = round % 2 == 0 ? row->early : row->late;
            best = std::min(best, NsPerArgument(*row));
        }
    }

    for (const Row& row : rows)
    {
        const double ns = std::min(row.early, row.late);
        std::printf("time;%s;%d;%s;%s;%.3f;%.1f;%d\n",
                    row.call.c_str(),
                    row.order,
                    row.work->name.c_str(),
                    row.method.c_str(),
                    ns,
                    100.0 * std::fabs(row.early - row.late) / ns,
                    row.derived ? 1 : 0);
    }
}

template <int... kOrders, typename Visit>
void ForEachOrder(std::integer_sequence<int, kOrders...>, const Visit& visit) {
    (visit.template operator()<kOrders>(), ...);
}

Work Range(const std::string& text, std::size_t count) {
    Work work{text, {}, {}};
    double from = 0.0;
    double to = 0.0;

    if (std::sscanf(text.c_str(), "%lf-%lf", &from, &to) != 2 || !(from >= 0.0 && from < to))
    {
        std::fprintf(stderr, "\"%s\" is not a range such as 0-32\n", text.c_str());
        std::exit(2);
    }

    std::mt19937_64 random(20261224);
    std::uniform_real_distribution<double> any(from, to);

    for (std::size_t i = 0; i < count; ++i)
    {
        work.x.push_back(any(random));
    }

    return work;
}

// "order x" on each line and an empty line after each call, as for the option probe. A call has one
// order, so another one begins a new call. A line of another kind ends the program.
Work File(const std::string& name, const std::string& path) {
    constexpr std::size_t kMost = std::size_t{1} << 20;
    Work work{name, {}, {}};
    std::ifstream in(path);
    int last = -1;
    const auto end = [&] {
        if (last >= 0 && (work.calls.empty() || work.calls.back().first < work.x.size()))
        {
            work.calls.emplace_back(work.x.size(), last);
        }
    };

    for (std::string line; std::getline(in, line);)
    {
        std::istringstream numbers(line);
        std::string more;
        int order = 0;
        double x = 0.0;

        if (!(numbers >> more))
        {
            end();
            continue;
        }

        numbers.str(line);
        numbers.clear();

        if (!(numbers >> order >> x) || numbers >> more || order < 0 || order > boys::kMaxOrder ||
            !(x >= 0.0))
        {
            std::fprintf(stderr,
                         "%s has the line \"%s\", which is not \"order x\" with an order from 0 to "
                         "%d and x >= 0\n",
                         path.c_str(),
                         line.c_str(),
                         boys::kMaxOrder);
            std::exit(2);
        }

        if (work.x.size() == kMost)
        {
            std::fprintf(stderr,
                         "%s has more than %zu arguments; the first ones are used\n",
                         path.c_str(),
                         kMost);
            break;
        }

        if (order != last)
        {
            end();
        }

        last = order;
        work.x.push_back(x);
    }

    end();

    if (work.x.empty())
    {
        std::fprintf(stderr, "%s has no lines with an order and an x\n", path.c_str());
        std::exit(2);
    }

    return work;
}

} // namespace

// compare SECONDS COUNT RANGES [NAME FILE]...: the ranges as 0-32,32-106, and files of calls.
int main(int count, char** values) {
    if (count < 4 || count % 2 != 0)
    {
        std::fputs("tools/compare_libraries.py runs this program\n", stderr);
        return 2;
    }

    const double seconds = std::atof(values[1]);
    const std::size_t together = static_cast<std::size_t>(std::atoll(values[2]));
    std::vector<Work> works;
    std::istringstream ranges(values[3]);

    for (std::string range; std::getline(ranges, range, ',');)
    {
        works.push_back(Range(range, together));
        Expected many{Range(range, 20000), {}};
        many.exact.resize(many.work.x.size());

        for (std::size_t i = 0; i < many.exact.size(); ++i)
        {
            boys::reference::AllOrders(many.work.x[i], many.exact[i].f);
        }

        ForEachOrder(compare::Orders{}, [&]<int kOrder>() { ErrorsAt<kOrder>(many); });
        std::fflush(stdout);
    }

    std::vector<Row> rows;

    for (const Work& work : works)
    {
        ForEachOrder(compare::Orders{}, [&]<int kOrder>() { AddOrder<kOrder>(work, rows); });
    }

    std::vector<Work> files;

    for (int i = 4; i < count; i += 2)
    {
        files.push_back(File(values[i], values[i + 1]));
    }

    ErrorsOfIntegrals<boys::FunctionTable>(true);
    ErrorsOfIntegrals<boys::Option<boys::Route::kChebyshev>>(false);
    compare::OthersAtRunTime::ForEach([]<typename Method>() { ErrorsOfIntegrals<Method>(false); });
    std::fflush(stdout);

    for (const Work& file : files)
    {
        const auto add = [&]<typename Method>() {
            ErrorsOf<Method>(file);
            AddRunTime<Method>(file, rows);
        };
        Own::ForEach(add);
        compare::OthersAtRunTime::ForEach(add);
    }

    Time(rows, seconds);
    return 0;
}
