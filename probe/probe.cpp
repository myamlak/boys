/// \file
/// The option probe. It measures every option of the library in the kind of call, with the orders
/// and the arguments of the user's own program, and writes the fastest ones into a file that makes
/// them the library's defaults. The same main program serves the CPU and a CUDA device.

#include "probe.hpp"

#include <algorithm>
#include <boys/every_option.hpp>
#include <boys/version.hpp>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iterator>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <tuple>

namespace {

using boys::Call;
using probe::Candidate;
using probe::Work;

constexpr const char* kHelp =
    R"(Measures every option of boys on this machine and can write the fastest ones as your defaults.
All options share the same accuracy guarantee, so this is about time alone.

What your program does. A file of its own calls gives the best answer:
  --calls-file FILE  one "order x" on each line, or x alone. An empty line stands between two calls.
                     Without empty lines the file is one call, or calls of --count arguments. A
                     CUDA device gets all arguments of one order together.
or describe it:
  --orders LIST      the highest orders of the calls: 8, or 0-4, or with weights 0:10,2:30,4:5
                     (default 0-32)
  --x FROM-TO        arguments between two numbers, evenly spread (default 0-60)
  --x-log FROM-TO    the same with the logarithm evenly spread, for programs with many small
                     arguments, such as 0.001-40
  --count N          arguments in one call (default 64 on the CPU, 65536 on a CUDA device)
and for both:
  --other-data N     KiB of other data your program reads between two calls (default 0). It pushes
                     the library's tables out of the caches, as in a real program. A CUDA device
                     reads it in the kernels for single and all-orders.
  --layout L         order or argument: which values stand together in the calls for all orders at
                     many arguments (default order)
  --calls LIST       only these calls: single, all-orders, fixed-n, all-n, all-n-at-orders
  --precision P      fp64 or fp32 alone

How to measure:
  --seconds N        for how long (default 30)
  --margin N         the function table stays the default unless another option is more than N percent
                     faster (default 5)

What to do with the times:
  --write FILE       write the defaults, usually to boys_own_defaults.hpp. A file that is there keeps
                     the part of the other probe, so the CPU and a CUDA device can share one.
  --all              print the time of every option
  --csv FILE         the same as a table for other programs
)";

struct Kind {
    Call call;
    const char* name; // on the command line
    const char* code;
    const char* text;
};

constexpr Kind kKinds[] = {
    {Call::kSingle, "single", "kSingle", "one order at one argument"},
    {Call::kAllOrders, "all-orders", "kAllOrders", "all orders at one argument"},
    {Call::kFixedN, "fixed-n", "kFixedN", "one order at many arguments"},
    {Call::kAllN, "all-n", "kAllN", "all orders at many arguments"},
    {Call::kAllNAtOrders,
     "all-n-at-orders",
     "kAllNAtOrders",
     "all orders at many arguments, an order for each"},
};

struct Settings {
    std::vector<std::pair<int, double>> orders; // with their weights
    bool ordersGiven = false;
    double from = 0.0;
    double to = 60.0;
    bool logarithmic = false; // the spread of the arguments
    std::string callsFile;
    std::size_t count = 0;
    std::size_t otherData = 0;
    bool byArgument = false;
    std::vector<Call> calls;
    bool fp64 = true;
    bool fp32 = true;
    double seconds = 30.0;
    double margin = 5.0;
    bool all = false;
    std::string csv;
    std::string write;
    std::string line; // the command line, for the file
};

[[noreturn]] void Refuse(const std::string& what) {
    throw std::invalid_argument(what);
}

double Number(std::string_view text) {
    double value = 0.0;
    std::istringstream in{std::string(text)};
    in >> value;

    if (!in || !in.eof() || !(value >= 0.0) || !std::isfinite(value))
    {
        Refuse("\"" + std::string(text) + "\" is not a number from 0 on");
    }

    return value;
}

// A whole number of things from the smallest to the largest there may be.
std::size_t Whole(std::string_view text, std::size_t smallest, std::size_t largest) {
    const double value = Number(text);

    if (value < static_cast<double>(smallest) || value > static_cast<double>(largest) ||
        value != std::floor(value))
    {
        Refuse("\"" + std::string(text) + "\" is not a whole number from " +
               std::to_string(smallest) + " to " + std::to_string(largest));
    }

    return static_cast<std::size_t>(value);
}

int Order(std::string_view text) {
    const double value = Number(text);

    if (value > boys::kMaxOrder || value != std::floor(value))
    {
        Refuse("\"" + std::string(text) + "\" is not an order from 0 to " +
               std::to_string(boys::kMaxOrder));
    }

    return static_cast<int>(value);
}

std::vector<std::string> Split(const std::string& text, char at) {
    std::vector<std::string> parts;
    std::size_t begin = 0;

    for (std::size_t end = text.find(at); end != std::string::npos; end = text.find(at, begin))
    {
        parts.push_back(text.substr(begin, end - begin));
        begin = end + 1;
    }

    parts.push_back(text.substr(begin));
    return parts;
}

std::vector<std::pair<int, double>> Orders(const std::string& list) {
    std::vector<std::pair<int, double>> orders;
    double sum = 0.0;

    for (const std::string& part : Split(list, ','))
    {
        const std::vector<std::string> weighted = Split(part, ':');
        const std::vector<std::string> ends = Split(weighted[0], '-');

        if (weighted.size() > 2 || ends.size() > 2)
        {
            Refuse("\"" + part +
                   "\" is not an order, such as 8 or 0-4, or one with a weight, 0-4:10");
        }

        const double weight = weighted.size() > 1 ? Number(weighted[1]) : 1.0;
        const int first = Order(ends[0]);
        const int last = Order(ends.back());
        sum += weight * std::max(0, last - first + 1);

        for (int n = first; n <= last; ++n)
        {
            orders.emplace_back(n, weight);
        }
    }

    if (!(sum > 0.0) || !std::isfinite(sum))
    {
        Refuse("--orders needs at least one order with a weight above 0");
    }

    return orders;
}

// Two numbers with a minus sign between them. One after an e belongs to a number, as in 1e-3-40.
std::pair<double, double> FromTo(const std::string& text) {
    std::size_t at = text.find('-');

    while (at != std::string::npos && at > 0 && (text[at - 1] == 'e' || text[at - 1] == 'E'))
    {
        at = text.find('-', at + 1);
    }

    if (at == std::string::npos)
    {
        Refuse("\"" + text + "\" is not two numbers, such as 0-60");
    }

    const std::pair<double, double> ends{Number(text.substr(0, at)), Number(text.substr(at + 1))};

    if (!(ends.first < ends.second))
    {
        Refuse("in \"" + text + "\" the second number has to be the larger one");
    }

    return ends;
}

Settings Read(const std::vector<std::string>& arguments) {
    Settings s;
    s.orders = Orders("0-32");

    if constexpr (probe::kKnownOrder >= 0)
    {
        s.orders = {{probe::kKnownOrder, 1.0}};
    }

    for (std::size_t i = 0; i < arguments.size(); ++i)
    {
        const std::string& name = arguments[i];
        s.line += " " + name;

        if (name == "--all")
        {
            s.all = true;
            continue;
        }

        if (i + 1 == arguments.size())
        {
            Refuse(name + " is not known or needs a value; --help lists what there is");
        }

        const std::string& value = arguments[++i];
        s.line += " " + value;

        if (name == "--orders")
        {
            if constexpr (probe::kKnownOrder >= 0)
            {
                Refuse("this probe is built for order " + std::to_string(probe::kKnownOrder) +
                       " alone (BOYS_PROBE_ORDER)");
            }

            s.orders = Orders(value);
            s.ordersGiven = true;
        } else if (name == "--x" || name == "--x-log")
        {
            std::tie(s.from, s.to) = FromTo(value);
            s.logarithmic = name == "--x-log";

            if (s.logarithmic && !(s.from > 0.0))
            {
                Refuse("--x-log needs a first number above 0, such as 0.001-40");
            }
        } else if (name == "--calls-file")
        {
            s.callsFile = value;
        } else if (name == "--count")
        {
            s.count = Whole(value, 1, std::size_t{1} << 20);
        } else if (name == "--other-data")
        {
            s.otherData = Whole(value, 0, std::size_t{1} << 20) * 1024;
        } else if (name == "--layout")
        {
            if (value != "order" && value != "argument")
            {
                Refuse("--layout takes order or argument");
            }

            s.byArgument = value == "argument";
        } else if (name == "--calls")
        {
            for (const std::string& one : Split(value, ','))
            {
                const auto* const kind = std::find_if(std::begin(kKinds),
                                                      std::end(kKinds),
                                                      [&](const Kind& k) { return k.name == one; });

                if (kind == std::end(kKinds))
                {
                    Refuse("there is no call \"" + one + "\"; --help lists them");
                }

                s.calls.push_back(kind->call);
            }
        } else if (name == "--precision")
        {
            if (value != "fp64" && value != "fp32" && value != "both")
            {
                Refuse("--precision takes fp64, fp32 or both");
            }

            s.fp64 = value != "fp32";
            s.fp32 = value != "fp64";
        } else if (name == "--seconds")
        {
            s.seconds = Number(value);
        } else if (name == "--margin")
        {
            s.margin = Number(value);
        } else if (name == "--csv")
        {
            s.csv = value;
        } else if (name == "--write")
        {
            s.write = value;
        } else
        {
            Refuse(name + " " + value + " is not known; --help lists what there is");
        }
    }

    return s;
}

// Draws orders with their weights.
class OrderDraw {
public:
    explicit OrderDraw(const std::vector<std::pair<int, double>>& orders) : orders_(orders) {
        std::vector<double> weights;

        for (const auto& [order, weight] : orders)
        {
            weights.push_back(weight);
        }

        draw_ = std::discrete_distribution<std::size_t>(weights.begin(), weights.end());
    }

    int operator()(std::mt19937_64& random) {
        return orders_[draw_(random)].first;
    }

private:
    std::vector<std::pair<int, double>> orders_;
    std::discrete_distribution<std::size_t> draw_;
};

// Reads "x" or "order x" on each line. An empty line ends a call: ends gets the number of arguments
// so far. A file without empty lines is one call if oneCall is set.
void ReadFile(const std::string& path, Work& work, std::vector<std::size_t>& ends, bool oneCall) {
    constexpr std::size_t kMost = std::size_t{1} << 20;
    std::ifstream in(path);

    if (!in)
    {
        Refuse("cannot open " + path);
    }

    for (std::string line; std::getline(in, line);)
    {
        std::istringstream numbers(line);
        std::string first;
        std::string second;
        std::string more;

        if (!(numbers >> first))
        {
            ends.push_back(work.x.size());
            continue;
        }

        if (work.x.size() == kMost)
        {
            std::printf(
                "%s has more than %zu arguments; the first ones are used\n", path.c_str(), kMost);
            break;
        }

        if (numbers >> second)
        {
            if (numbers >> more)
            {
                Refuse(path + " has the line \"" + line + "\", which is more than \"order x\"");
            }

            work.order.push_back(Order(first));
            first = second;
        }

        work.x.push_back(Number(first));
    }

    if (work.x.empty() || (!work.order.empty() && work.order.size() != work.x.size()))
    {
        Refuse(path + " needs one number on each line, or \"order x\" on each line");
    }

    if (!ends.empty() || oneCall)
    {
        ends.push_back(work.x.size());
    }
}

// A device computes many arguments of one order at a time: puts them together, in the sequence they
// came, and repeats them until there are enough.
void ForDevice(Work& work, std::size_t enough) {
    const std::size_t given = work.x.size();

    for (std::size_t i = 0; work.x.size() < enough; ++i)
    {
        work.x.push_back(work.x[i % given]);

        if (!work.order.empty())
        {
            work.order.push_back(work.order[i % given]);
        }
    }

    if (work.order.empty())
    {
        return;
    }

    std::vector<std::size_t> from(work.x.size());
    std::iota(from.begin(), from.end(), std::size_t{0});
    std::stable_sort(from.begin(), from.end(), [&](std::size_t a, std::size_t b) {
        return work.order[a] < work.order[b];
    });
    const Work before = work;

    for (std::size_t i = 0; i < from.size(); ++i)
    {
        work.x[i] = before.x[from[i]];
        work.order[i] = before.order[from[i]];
    }
}

Work Make(const Settings& s) {
    Work work;
    work.otherData = s.otherData;
    work.byArgument = s.byArgument;
    const bool cpu = std::string_view(probe::kTarget) == "kCpu";
    const std::size_t count = s.count > 0 ? s.count : cpu ? 64 : 65536;
    // So many that a processor cannot learn the sequence by heart.
    const std::size_t total = cpu ? std::max<std::size_t>(32768, 4 * count) : std::size_t{1} << 20;
    std::mt19937_64 random(20261224);
    std::vector<std::size_t> ends;

    if (!s.callsFile.empty())
    {
        ReadFile(s.callsFile, work, ends, s.count == 0);

        if (!work.order.empty() && (s.ordersGiven || probe::kKnownOrder >= 0))
        {
            Refuse("the orders come from the file; leave --orders and BOYS_PROBE_ORDER out");
        }
    } else
    {
        const double from = s.logarithmic ? std::log(s.from) : s.from;
        const double to = s.logarithmic ? std::log(s.to) : s.to;
        std::uniform_real_distribution<double> any(from, to);

        for (std::size_t i = 0; i < total; ++i)
        {
            const double value = any(random);
            work.x.push_back(s.logarithmic ? std::exp(value) : value);
        }
    }

    OrderDraw draw(s.orders);

    if (!cpu && !s.callsFile.empty())
    {
        ForDevice(work, total);
        ends.clear();
    }

    std::size_t end = 0; // of the call that argument i belongs to
    auto next = ends.begin();

    for (std::size_t i = 0; i < work.x.size(); ++i)
    {
        const bool starts = i == end;

        if (starts)
        {
            next = std::upper_bound(next, ends.end(), i);
            end = next == ends.end() ? i + count : *next;
        }

        if (work.order.size() == i)
        {
            work.order.push_back(starts ? draw(random) : work.order[i - 1]);
        }

        // The calls of the library take one order.
        if (starts || work.order[i] != work.order[i - 1])
        {
            work.blocks.push_back({i, 0, work.order[i]});
        }

        ++work.blocks.back().count;
        work.mixedOrders.push_back(std::uniform_int_distribution<int>(0, work.order[i])(random));
    }

    return work;
}

struct Result {
    const Candidate* candidate;
    double early = 1e300; // the best time in the first half of the rounds
    double late = 1e300; // and in the second

    double Ns() const {
        return std::min(early, late);
    }

    // How far the halves are apart, in percent. A large number means a busy machine.
    double Unrest() const {
        return 100.0 * std::fabs(early - late) / Ns();
    }
};

std::vector<Result> Measure(const std::vector<Candidate>& candidates,
                            const Settings& s,
                            const Work& work) {
    std::vector<Result> results;

    for (const Candidate& candidate : candidates)
    {
        const bool wanted =
            (candidate.fp64 ? s.fp64 : s.fp32) &&
            (s.calls.empty() ||
             std::find(s.calls.begin(), s.calls.end(), candidate.call) != s.calls.end());

        if (wanted)
        {
            results.push_back({&candidate});
        }
    }

    std::map<std::pair<Call, bool>, double> other;
    std::vector<std::size_t> sequence(results.size());

    for (std::size_t i = 0; i < sequence.size(); ++i)
    {
        sequence[i] = i;
        const Candidate& candidate = *results[i].candidate;
        other[{candidate.call, candidate.fp64}] = 0.0;
        candidate.nsPerArgument(); // the first time brings the tables into memory
    }

    // Every round measures every option once, in another sequence, so that a change of the clock
    // speed meets all of them.
    using Clock = std::chrono::steady_clock;
    std::mt19937_64 random(1);
    const auto start = Clock::now();
    const auto passed = [&] { return std::chrono::duration<double>(Clock::now() - start).count(); };

    for (int round = 0; round < 6 || passed() < s.seconds; ++round)
    {
        const bool late = passed() > 0.5 * s.seconds;
        std::shuffle(sequence.begin(), sequence.end(), random);

        for (auto& [key, ns] : other)
        {
            ns = probe::NsOfTheRest(work, key.first, key.second);
        }

        for (const std::size_t i : sequence)
        {
            double& best = late ? results[i].late : results[i].early;
            best = std::min(best, results[i].candidate->nsPerArgument());
        }
    }

    for (Result& result : results)
    {
        const double ns = other[{result.candidate->call, result.candidate->fp64}];
        result.early = result.early < 1e300 ? result.early - ns : result.late - ns;
        result.late = result.late < 1e300 ? result.late - ns : result.early;
    }

    return results;
}

// Whether it is the function table with its default settings.
bool IsTable(const Candidate& c) {
    return c.code == boys::CodeOf<boys::FunctionTable>();
}

// The option to use for one kind of call, from its results in the sequence of their times. A time
// that changes while it is measured has to be better by more than it changes.
const Result& Choose(const std::vector<Result>& sorted, double margin) {
    const auto table = std::find_if(
        sorted.begin(), sorted.end(), [](const Result& r) { return IsTable(*r.candidate); });

    const Result& fastest = sorted.front();

    if (table == sorted.end())
    {
        return fastest;
    }

    const double needed = std::max({margin, fastest.Unrest(), table->Unrest()});
    return table->Ns() <= fastest.Ns() * (1.0 + needed / 100.0) ? *table : fastest;
}

struct Choice {
    Kind kind;
    bool fp64;
    Result result;
    double tableNs;
};

void PrintAll(const std::vector<Result>& sorted, const Kind& kind, const Candidate* chosen) {
    std::printf("\n%s, %s\n  %-56s %8s %9s %8s\n",
                kind.text,
                chosen->fp64 ? "double" : "float",
                "option",
                "ns per x",
                "table KiB",
                "change");

    for (const Result& each : sorted)
    {
        std::printf("  %-56s %8.2f %9.0f %6.0f %%%s\n",
                    each.candidate->name.c_str(),
                    each.Ns(),
                    static_cast<double>(each.candidate->tableBytes) / 1024.0,
                    each.Unrest(),
                    each.candidate == chosen ? " <- best" : "");
    }
}

std::vector<Choice> Report(const std::vector<Result>& results, const Settings& s) {
    std::vector<Choice> choices;

    for (const bool fp64 : {true, false})
    {
        for (const Kind& kind : kKinds)
        {
            std::vector<Result> sorted;

            for (const Result& result : results)
            {
                if (result.candidate->call == kind.call && result.candidate->fp64 == fp64)
                {
                    sorted.push_back(result);
                }
            }

            if (sorted.empty())
            {
                continue;
            }

            std::sort(sorted.begin(), sorted.end(), [](const Result& a, const Result& b) {
                return a.Ns() < b.Ns();
            });
            const Result& chosen = Choose(sorted, s.margin);
            const auto table = std::find_if(sorted.begin(), sorted.end(), [](const Result& r) {
                return IsTable(*r.candidate);
            });
            choices.push_back({kind, fp64, chosen, table->Ns()});

            if (s.all)
            {
                PrintAll(sorted, kind, chosen.candidate);
            }
        }
    }

    if (s.all)
    {
        std::printf("\nchange: between the first and the second half of the time measured\n"
                    "table KiB: the memory of the coefficients for x below 32\n");
    }

    std::printf("\n%-23s %-45s %8s %15s\n", "call", "best option", "ns per x", "function table");
    double unrest = 0.0;

    for (const Choice& choice : choices)
    {
        unrest = std::max(unrest, choice.result.Unrest());
        std::printf("%-15s %-7s %-45s %8.2f %15.2f\n",
                    choice.kind.name,
                    choice.fp64 ? "double" : "float",
                    choice.result.candidate->name.c_str(),
                    choice.result.Ns(),
                    choice.tableNs);
    }

    // User-defined methods, whether they win or not.
    for (const Result& result : results)
    {
        const Candidate& c = *result.candidate;

        if (!c.header.empty() && !c.header.starts_with("boys/"))
        {
            const auto* const kind = std::find_if(std::begin(kKinds),
                                                  std::end(kKinds),
                                                  [&](const Kind& k) { return k.call == c.call; });
            std::printf("%-15s %-7s %-45s %8.2f\n",
                        kind->name,
                        c.fp64 ? "double" : "float",
                        (c.name + ", your method").c_str(),
                        result.Ns());
        }
    }

    if (unrest > 10.0)
    {
        std::printf(
            "\nSome of these times changed by %.0f %% while measuring. Close other programs, or "
            "measure longer\nwith --seconds.\n",
            unrest);
    }

    return choices;
}

void WriteCsv(const std::vector<Result>& results, const std::string& path) {
    std::ofstream out(path, std::ios::binary);
    out << "call,precision,option,ns_per_argument,change_percent,table_bytes,code\n";

    for (const Result& result : results)
    {
        const Candidate& c = *result.candidate;
        const auto* const kind = std::find_if(
            std::begin(kKinds), std::end(kKinds), [&](const Kind& k) { return k.call == c.call; });
        std::string name = "\"";
        for (const char letter : c.name)
        {
            if (letter == '"')
            {
                name += '"';
            }
            name += letter;
        }
        name += '"';
        out << kind->name << ',' << (c.fp64 ? "fp64" : "fp32") << ',' << name << ',' << result.Ns()
            << ',' << result.Unrest() << ',' << c.tableBytes << ",\"" << c.code << "\"\n";
    }

    if (!out)
    {
        Refuse("cannot write " + path);
    }
}

// The lines the other probe wrote into the file before, with their first and last line.
std::string PartOf(const std::string& path, const std::string& target) {
    std::ifstream in(path, std::ios::binary);
    std::string part;
    bool inside = false;

    for (std::string line; std::getline(in, line);)
    {
        if (!line.empty() && line.back() == '\r')
        {
            line.pop_back();
        }

        inside = inside || line == "// begin " + target;

        if (inside)
        {
            part += line + "\n";
        }

        inside = inside && line != "// end " + target;
    }

    return part;
}

// Whether the built-in default for the probe's target, precision and call is the function table.
template <boys::Target kTarget, typename Real> bool BuiltInIsTable(Call call) {
    switch (call)
    {
    case Call::kSingle:
        return std::same_as<typename boys::DefaultOption<kTarget, Real, Call::kSingle>::Type,
                            boys::FunctionTable>;
    case Call::kAllOrders:
        return std::same_as<typename boys::DefaultOption<kTarget, Real, Call::kAllOrders>::Type,
                            boys::FunctionTable>;
    case Call::kFixedN:
        return std::same_as<typename boys::DefaultOption<kTarget, Real, Call::kFixedN>::Type,
                            boys::FunctionTable>;
    case Call::kAllN:
        return std::same_as<typename boys::DefaultOption<kTarget, Real, Call::kAllN>::Type,
                            boys::FunctionTable>;
    case Call::kAllNAtOrders:
        return std::same_as<typename boys::DefaultOption<kTarget, Real, Call::kAllNAtOrders>::Type,
                            boys::FunctionTable>;
    }

    return true;
}

bool BuiltInIsTable(bool fp64, Call call) {
    if (std::string_view(probe::kTarget) == "kCpu")
    {
        return fp64 ? BuiltInIsTable<boys::Target::kCpu, double>(call)
                    : BuiltInIsTable<boys::Target::kCpu, float>(call);
    }

    return fp64 ? BuiltInIsTable<boys::Target::kCuda, double>(call)
                : BuiltInIsTable<boys::Target::kCuda, float>(call);
}

void WriteDefaults(const std::vector<Choice>& choices, const Settings& s) {
    const std::string target = probe::kTarget;
    std::vector<std::string> headers;
    std::string body;

    for (const Choice& choice : choices)
    {
        const Candidate& c = *choice.result.candidate;
        const std::string real = choice.fp64 ? "double" : "float";

        if (IsTable(c))
        {
            if (!BuiltInIsTable(choice.fp64, choice.kind.call))
            {
                body += "\n// " + std::string(choice.kind.text) + ", " + real + "\n";
                body += "template <> struct boys::DefaultOption<boys::Target::" + target + ", " +
                        real + ", boys::Call::" + choice.kind.code +
                        "> {\n    using Type = boys::FunctionTable;\n};\n";
            } else
            {
                body += "\n// " + std::string(choice.kind.text) + ", " + real +
                        ": the function table\n";
            }
            continue;
        }

        if (!c.header.empty())
        {
            headers.push_back("#include \"" + c.header + "\"\n");
        }

        std::string code = c.code;

        // One setting a line.
        for (std::size_t at = code.find(", "); at != std::string::npos; at = code.find(", ", at))
        {
            code.replace(at, 2, ",\n                              ");
        }

        body += "\n// " + std::string(choice.kind.text) + ", " + real + "\n";
        body += "template <> struct boys::DefaultOption<boys::Target::" + target + ", " + real +
                ", boys::Call::" + choice.kind.code + "> {\n    using Type = " + code + ";\n};\n";
    }

    std::sort(headers.begin(), headers.end());
    headers.erase(std::unique(headers.begin(), headers.end()), headers.end());
    // A backslash at the end of a comment would join the next line to it.
    std::string line = s.line;
    std::replace(line.begin(), line.end(), '\\', '/');
    std::string own =
        "// begin " + target + "\n// " + probe::Machine() + "\n// boys " + boys::kVersion +
        ", probe" +
        (probe::kKnownOrder >= 0 ? " with BOYS_PROBE_ORDER=" + std::to_string(probe::kKnownOrder)
                                 : "") +
        line + "\n";

    for (const std::string& header : headers)
    {
        own += header;
    }

    own += body + "// end " + target + "\n";
    const std::string other = PartOf(s.write, target == "kCpu" ? "kCuda" : "kCpu");
    const std::string first = target == "kCpu" ? own : other;
    const std::string second = target == "kCpu" ? other : own;
    std::ofstream out(s.write, std::ios::binary);
    out << "#pragma once\n\n// The default options of boys for this program, written by the option "
           "probe. Give the path of this\n// file to CMake as BOYS_OWN_DEFAULTS. What is not named "
           "here keeps the default of the library.\n\n#include \"boys/options.hpp\"\n"
        << (first.empty() ? "" : "\n") << first << (second.empty() ? "" : "\n") << second;
    out.close();

    if (!out)
    {
        Refuse("cannot write " + s.write);
    }
}

void Run(const Settings& s) {
    const Work work = Make(s);
    std::printf("%s\n", probe::Machine().c_str());
    const std::string warning = probe::Warning();

    if (!warning.empty())
    {
        std::printf("%s\n", warning.c_str());
    }

    double sum = 0.0;
    std::size_t far = 0;

    for (std::size_t i = 0; i < work.x.size(); ++i)
    {
        sum += work.order[i];
        far += work.x[i] >= 32.0 ? 1 : 0;
    }

    const double size = static_cast<double>(work.x.size());
    std::printf(
        "%zu arguments, %.0f %% of them from 32 on, where the default options do the same. Mean "
        "order %.1f, %s. %.0f together\n",
        work.x.size(),
        100.0 * static_cast<double>(far) / size,
        sum / size,
        probe::kKnownOrder >= 0 ? "known when compiling (not in all-n-at-orders)"
                                : "known only at run time",
        size / static_cast<double>(work.blocks.size()));

    if (s.callsFile.empty())
    {
        std::printf("These calls are made up. --calls-file measures those of your program.\n");
    }

    std::fflush(stdout);
    const std::vector<Candidate> candidates = probe::Candidates(work);
    const std::vector<Result> results = Measure(candidates, s, work);
    const std::vector<Choice> choices = Report(results, s);
    if (!s.csv.empty())
    {
        WriteCsv(results, s.csv);
    }

    if (!s.write.empty())
    {
        WriteDefaults(choices, s);
        std::printf("\nWritten to %s. To use it: cmake -DBOYS_OWN_DEFAULTS=<path of this file>\n",
                    s.write.c_str());
    } else
    {
        std::printf(
            "\nNothing is written. --write boys_own_defaults.hpp makes these your defaults.\n");
    }
}

} // namespace

int main(int count, char** values) {
    const std::vector<std::string> arguments(values + 1, values + count);

    if (std::find(arguments.begin(), arguments.end(), "--help") != arguments.end())
    {
        std::fputs(kHelp, stdout);
        return 0;
    }

    try
    {
        Run(Read(arguments));
        return 0;
    } catch (const std::exception& error)
    {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
