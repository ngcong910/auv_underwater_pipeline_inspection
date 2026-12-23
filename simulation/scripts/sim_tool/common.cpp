// Shared helpers of auv_sim_tool, see common.h.
#include "common.h"

#include <core/Console.h>
#include <core/SimulationManager.h>
#include <entities/SolidEntity.h>
#include <entities/StaticEntity.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdarg>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

#ifdef SIM_TOOL_HAVE_ZLIB
#include <zlib.h>
// stb_image_write lets the caller supply the compressor; the result is released by stb with free()
static unsigned char* CompressWithZlib(unsigned char* data, int size, int* outSize, int quality)
{
    uLongf capacity = compressBound(static_cast<uLong>(size));
    unsigned char* out = static_cast<unsigned char*>(std::malloc(capacity));
    if(out == nullptr)
        return nullptr;
    if(compress2(out, &capacity, data, static_cast<uLong>(size), quality) != Z_OK)
    {
        std::free(out);
        return nullptr;
    }
    *outSize = static_cast<int>(capacity);
    return out;
}
#define STBIW_ZLIB_COMPRESS CompressWithZlib
#endif

// The library may contain its own copy of these functions: keep ours private to this file
#define STB_IMAGE_WRITE_STATIC
#define STB_IMAGE_WRITE_IMPLEMENTATION
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#endif
#include <stb_image_write.h>
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

namespace fs = std::filesystem;

namespace simtool
{

/// Rounding noise such as 1e-19 (and -0) is written as 0.
static double WithoutNoise(double value)
{
    return std::fabs(value) < 1e-14 ? 0.0 : value;
}

static std::string FormatV(const char* format, va_list args)
{
    va_list copy;
    va_copy(copy, args);
    const int n = std::vsnprintf(nullptr, 0, format, copy);
    va_end(copy);
    if(n <= 0)
        return "";
    std::string text(static_cast<size_t>(n) + 1, '\0');
    std::vsnprintf(text.data(), text.size(), format, args);
    text.resize(static_cast<size_t>(n));
    return text;
}

std::string Format(const char* format, ...)
{
    va_list args;
    va_start(args, format);
    std::string text = FormatV(format, args);
    va_end(args);
    return text;
}

// ---------------------------------------------------------------------------------------------------------
// Output
// ---------------------------------------------------------------------------------------------------------

static std::FILE* resultStream = nullptr;

void SplitLibraryLog()
{
    std::fflush(stdout);
#ifdef _WIN32
    const int copy = _dup(_fileno(stdout));
    _dup2(_fileno(stderr), _fileno(stdout));
    resultStream = copy >= 0 ? _fdopen(copy, "w") : nullptr;
#else
    const int copy = dup(fileno(stdout));
    if(dup2(fileno(stderr), fileno(stdout)) < 0)
        std::fprintf(stderr, "[auv_sim_tool] cannot redirect the library log\n");
    resultStream = copy >= 0 ? fdopen(copy, "w") : nullptr;
#endif
    // The library calls abort() after a critical message: without a buffer that message is never lost
    std::setvbuf(stdout, nullptr, _IONBF, 0);
}

void Out(const char* format, ...)
{
    va_list args;
    va_start(args, format);
    const std::string text = FormatV(format, args);
    va_end(args);
    std::FILE* stream = resultStream != nullptr ? resultStream : stdout;
    std::fputs(text.c_str(), stream);
    std::fflush(stream);
}

void Note(const char* format, ...)
{
    va_list args;
    va_start(args, format);
    const std::string text = FormatV(format, args);
    va_end(args);
    std::fprintf(stderr, "[auv_sim_tool] %s\n", text.c_str());
    std::fflush(stderr);
}

void ExitNow(int code)
{
    std::fflush(nullptr);
    std::_Exit(code);
}

// ---------------------------------------------------------------------------------------------------------
// Command line
// ---------------------------------------------------------------------------------------------------------

bool ParseNumber(const std::string& text, double& value)
{
    const size_t first = text.find_first_not_of(" \t");
    if(first == std::string::npos)
        return false;
    const size_t last = text.find_last_not_of(" \t");
    const std::string trimmed = text.substr(first, last - first + 1);
    char* end = nullptr;
    errno = 0;
    value = std::strtod(trimmed.c_str(), &end);
    return end == trimmed.c_str() + trimmed.size() && std::isfinite(value) && errno != ERANGE;
}

Args::Args(int argc, char** argv, int first, const std::vector<std::string>& valueOptions, const std::vector<std::string>& flags)
{
    for(int i = first; i < argc; ++i)
    {
        std::string text = argv[i];
        if(text.rfind("--", 0) != 0)
            throw ToolError("unexpected argument '" + text + "' (options start with --)");
        std::string name = text.substr(2);
        std::string value;
        bool attached = false;
        const size_t eq = name.find('=');
        if(eq != std::string::npos)
        {
            value = name.substr(eq + 1);
            name.resize(eq);
            attached = true;
        }
        if(std::find(flags.begin(), flags.end(), name) != flags.end())
        {
            if(attached)
                throw ToolError("option --" + name + " takes no value");
            value = "1";
        }
        else if(std::find(valueOptions.begin(), valueOptions.end(), name) != valueOptions.end())
        {
            if(!attached)
            {
                if(i + 1 >= argc)
                    throw ToolError("option --" + name + " needs a value");
                value = argv[++i];
            }
        }
        else
            throw ToolError("unknown option --" + name);
        if(!values_.emplace(name, value).second)
            throw ToolError("option --" + name + " is given twice");
    }
}

bool Args::Has(const std::string& name) const
{
    return values_.count(name) != 0;
}

std::string Args::Str(const std::string& name) const
{
    auto it = values_.find(name);
    if(it == values_.end() || it->second.empty())
        throw ToolError("option --" + name + " is required");
    return it->second;
}

std::string Args::Str(const std::string& name, const std::string& fallback) const
{
    auto it = values_.find(name);
    return it == values_.end() ? fallback : it->second;
}

double Args::Num(const std::string& name, double fallback, double lowest, double highest) const
{
    auto it = values_.find(name);
    if(it == values_.end())
        return fallback;
    double value = 0;
    if(!ParseNumber(it->second, value))
        throw ToolError("option --" + name + ": '" + it->second + "' is not a number");
    if(value < lowest || value > highest)
        throw ToolError(Format("option --%s must be between %g and %g", name.c_str(), lowest, highest));
    return value;
}

int Args::Int(const std::string& name, int fallback, int lowest, int highest) const
{
    const double value = Num(name, fallback, lowest, highest);
    if(value != std::floor(value))
        throw ToolError("option --" + name + " must be a whole number");
    return static_cast<int>(value);
}

std::string Args::Choice(const std::string& name, const std::string& fallback, const std::vector<std::string>& allowed) const
{
    const std::string value = Str(name, fallback);
    if(std::find(allowed.begin(), allowed.end(), value) != allowed.end())
        return value;
    std::string list;
    for(const std::string& a : allowed)
        list += (list.empty() ? "" : ", ") + a;
    throw ToolError("option --" + name + ": '" + value + "' is not one of " + list);
}

// ---------------------------------------------------------------------------------------------------------
// Files
// ---------------------------------------------------------------------------------------------------------

bool FileExists(const std::string& path)
{
    std::error_code ec;
    return fs::is_regular_file(path, ec);
}

void MakeDirectory(const std::string& path)
{
    std::error_code ec;
    fs::create_directories(path, ec);
    if(!fs::is_directory(path, ec))
        throw ToolError("cannot create the folder " + path);
}

std::string DataDirectory(const std::string& path)
{
    std::error_code ec;
    if(!fs::is_directory(path, ec))
        throw ToolError("the data directory " + path + " does not exist");
    std::string dir = path;
    std::replace(dir.begin(), dir.end(), '\\', '/');
    if(dir.back() != '/')
        dir.push_back('/');
    return dir;
}

std::string ScenarioPath(const std::string& path, const std::string& dataDir)
{
    if(FileExists(path))
        return path;
    if(FileExists(dataDir + path))
        return dataDir + path;
    throw ToolError("the scenario file " + path + " does not exist");
}

static std::vector<std::string> SplitCsvLine(const std::string& line)
{
    std::vector<std::string> cells(1);
    bool quoted = false;
    for(size_t i = 0; i < line.size(); ++i)
    {
        const char c = line[i];
        if(quoted)
        {
            if(c == '"' && i + 1 < line.size() && line[i + 1] == '"')
                cells.back().push_back(line[++i]);
            else if(c == '"')
                quoted = false;
            else
                cells.back().push_back(c);
        }
        else if(c == '"')
            quoted = true;
        else if(c == ',')
            cells.emplace_back();
        else
            cells.back().push_back(c);
    }
    for(std::string& cell : cells)
    {
        const size_t first = cell.find_first_not_of(" \t\r");
        const size_t last = cell.find_last_not_of(" \t\r");
        cell = first == std::string::npos ? "" : cell.substr(first, last - first + 1);
    }
    return cells;
}

CsvTable CsvTable::Read(const std::string& path)
{
    std::ifstream file(path, std::ios::binary);
    if(!file)
        throw ToolError("cannot read " + path);
    CsvTable table;
    table.path_ = path;
    std::string line;
    int number = 0;
    while(std::getline(file, line))
    {
        ++number;
        if(number == 1 && line.compare(0, 3, "\xEF\xBB\xBF") == 0)
            line.erase(0, 3);
        const size_t first = line.find_first_not_of(" \t\r");
        if(first == std::string::npos || line[first] == '#')
            continue;
        std::vector<std::string> cells = SplitCsvLine(line);
        if(table.header_.empty())
        {
            table.header_ = cells;
            for(size_t i = 0; i < cells.size(); ++i)
                if(std::count(cells.begin(), cells.end(), cells[i]) != 1)
                    throw ToolError(path + ": column '" + cells[i] + "' appears more than once");
            continue;
        }
        if(cells.size() != table.header_.size())
            throw ToolError(Format("%s line %d has %zu cells, the header has %zu", path.c_str(), number, cells.size(), table.header_.size()));
        table.rows_.push_back(std::move(cells));
        table.lines_.push_back(number);
    }
    if(table.header_.empty())
        throw ToolError(path + " is empty");
    return table;
}

bool CsvTable::HasColumn(const std::string& name) const
{
    return std::find(header_.begin(), header_.end(), name) != header_.end();
}

void CsvTable::Require(const std::vector<std::string>& columns) const
{
    for(const std::string& name : columns)
        Column(name);
}

size_t CsvTable::Column(const std::string& name) const
{
    auto it = std::find(header_.begin(), header_.end(), name);
    if(it == header_.end())
        throw ToolError(path_ + ": column '" + name + "' is missing");
    return static_cast<size_t>(it - header_.begin());
}

std::string CsvTable::Where(size_t row) const
{
    return Format("%s line %d", path_.c_str(), lines_.at(row));
}

const std::string& CsvTable::Text(size_t row, const std::string& column) const
{
    return rows_.at(row)[Column(column)];
}

std::string CsvTable::Text(size_t row, const std::string& column, const std::string& fallback) const
{
    if(!HasColumn(column) || Text(row, column).empty())
        return fallback;
    return Text(row, column);
}

double CsvTable::Number(size_t row, const std::string& column) const
{
    double value = 0;
    if(!ParseNumber(Text(row, column), value))
        throw ToolError(Where(row) + ": '" + Text(row, column) + "' in column " + column + " is not a number");
    return value;
}

double CsvTable::Number(size_t row, const std::string& column, double fallback) const
{
    return !HasColumn(column) || Text(row, column).empty() ? fallback : Number(row, column);
}

CsvWriter::CsvWriter(const std::string& path, const std::vector<std::string>& header, bool append) : path_(path), columns_(header.size())
{
    const bool continued = append && FileExists(path);
    if(continued && CsvTable::Read(path).Header() != header)
        throw ToolError(path + " has other columns and cannot be continued");
    file_ = std::fopen(path.c_str(), continued ? "ab" : "wb");
    if(file_ == nullptr)
        throw ToolError("cannot write " + path);
    if(continued)
        return;
    for(const std::string& name : header)
        Text(name);
    EndRow();
}

CsvWriter::~CsvWriter()
{
    if(file_ != nullptr)
        std::fclose(file_);
}

void CsvWriter::Separator()
{
    if(cell_ >= columns_)
        throw ToolError("internal error: too many cells in a row of " + path_);
    if(cell_++ > 0)
        std::fputc(',', file_);
}

CsvWriter& CsvWriter::Text(const std::string& value)
{
    Separator();
    if(value.find_first_of(",\"\n") == std::string::npos)
        std::fputs(value.c_str(), file_);
    else
    {
        std::fputc('"', file_);
        for(char c : value)
        {
            if(c == '"')
                std::fputc('"', file_);
            std::fputc(c, file_);
        }
        std::fputc('"', file_);
    }
    return *this;
}

CsvWriter& CsvWriter::Num(double value, int digits)
{
    Separator();
    std::fprintf(file_, "%.*g", digits, WithoutNoise(value));
    return *this;
}

CsvWriter& CsvWriter::Empty()
{
    Separator();
    return *this;
}

void CsvWriter::EndRow()
{
    if(cell_ != columns_)
        throw ToolError(Format("internal error: %zu cells instead of %zu in a row of %s", cell_, columns_, path_.c_str()));
    std::fputc('\n', file_);
    cell_ = 0;
}

void CsvWriter::Flush()
{
    if(file_ != nullptr)
        std::fflush(file_);
}

void CsvWriter::Close()
{
    if(file_ == nullptr)
        return;
    const bool bad = std::ferror(file_) != 0;
    const bool closed = std::fclose(file_) == 0;
    file_ = nullptr;
    if(bad || !closed)
        throw ToolError("writing " + path_ + " failed (disk full?)");
}

void WriteTextFile(const std::string& path, const std::string& text)
{
    std::ofstream file(path, std::ios::binary);
    file << text;
    file.close();
    if(!file)
        throw ToolError("cannot write " + path);
}

// ---------------------------------------------------------------------------------------------------------
// JSON
// ---------------------------------------------------------------------------------------------------------

std::string JsonStr(const std::string& value)
{
    std::string text = "\"";
    for(char c : value)
    {
        if(c == '"' || c == '\\')
            text += std::string("\\") + c;
        else if(static_cast<unsigned char>(c) < 0x20)
            text += Format("\\u%04x", c);
        else
            text += c;
    }
    return text + "\"";
}

std::string JsonNum(double value, int digits)
{
    return std::isfinite(value) ? Format("%.*g", digits, WithoutNoise(value)) : "null";
}

std::string JsonVec(const sf::Vector3& v)
{
    return "[" + JsonNum(v.x()) + ", " + JsonNum(v.y()) + ", " + JsonNum(v.z()) + "]";
}

std::string JsonMat(const sf::Matrix3& m)
{
    return "[" + JsonVec(m.getRow(0)) + ", " + JsonVec(m.getRow(1)) + ", " + JsonVec(m.getRow(2)) + "]";
}

// ---------------------------------------------------------------------------------------------------------
// PNG
// ---------------------------------------------------------------------------------------------------------

void WritePngRgb(const std::string& path, const uint8_t* rgb, int width, int height)
{
    // Rendered images: level 4 with a fixed "up" filter is within a few per cent of the best size at a fraction of the time
    static const bool configured = []() {
#ifdef SIM_TOOL_HAVE_ZLIB
        stbi_write_png_compression_level = 4;
#endif
        stbi_write_force_png_filter = 2;
        return true;
    }();
    (void)configured;

    int size = 0;
    unsigned char* png = stbi_write_png_to_mem(const_cast<unsigned char*>(rgb), width * 3, width, height, 3, &size);
    if(png == nullptr)
        throw ToolError("out of memory while compressing " + path);
    std::FILE* file = std::fopen(path.c_str(), "wb");
    const bool written = file != nullptr && std::fwrite(png, 1, static_cast<size_t>(size), file) == static_cast<size_t>(size);
    const bool closed = file != nullptr && std::fclose(file) == 0;
    std::free(png);
    if(!written || !closed)
        throw ToolError("cannot write " + path);
}

// ---------------------------------------------------------------------------------------------------------
// Poses
// ---------------------------------------------------------------------------------------------------------

sf::Transform MakePose(double x, double y, double z, double roll, double pitch, double yaw)
{
    return sf::Transform(sf::Quaternion(yaw, pitch, roll), sf::Vector3(x, y, z));
}

void RollPitchYaw(const sf::Matrix3& r, double& roll, double& pitch, double& yaw)
{
    sf::Scalar y, p, x;
    r.getEulerYPR(y, p, x);
    roll = x;
    pitch = p;
    yaw = y;
}

// ---------------------------------------------------------------------------------------------------------
// Scenario loading
// ---------------------------------------------------------------------------------------------------------

void StaticBodies::Collect(sf::SimulationManager& sim)
{
    for(unsigned int i = 0; sf::Entity* entity = sim.GetEntity(i); ++i)
    {
        if(entity->GetType() != sf::EntityType::STATIC || static_cast<sf::StaticEntity*>(entity)->GetStaticType() != sf::StaticEntityType::OBSTACLE)
            continue;
        Box box{entity, sf::V0(), sf::V0()};
        entity->GetAabb(box.low, box.high);
        boxes_.push_back(box);
    }
}

void StaticBodies::ShowWithin(const sf::Vector3& centre, double radius) const
{
    for(const Box& box : boxes_)
    {
        const sf::Vector3 nearest(btClamped(centre.x(), box.low.x(), box.high.x()), btClamped(centre.y(), box.low.y(), box.high.y()),
                                  btClamped(centre.z(), box.low.z(), box.high.z()));
        box.entity->SetRenderable(radius <= 0 || (nearest - centre).length() <= radius);
    }
}

void CheckShaderFolder(const std::string& used)
{
    const char* variable = std::getenv("STONEFISH_SHADER_PATH");
    if(variable == nullptr || *variable == '\0')
        return;
    std::string wanted = variable;
    if(wanted.back() != '/' && wanted.back() != '\\')
        wanted.push_back('/');
    if(used != wanted)
        throw ToolError("STONEFISH_SHADER_PATH is set, but this build of the Stonefish library ignores it and reads " + used + " (rebuild the library)");
}

ToolScenarioParser::ToolScenarioParser(sf::SimulationManager* sm, Skip skip) : sf::ScenarioParser(sm), skip_(skip)
{
}

bool ToolScenarioParser::Unwanted(const tinyxml2::XMLElement* element) const
{
    const std::string name = element->Name();
    if(name == "light")
        return skip_.lights;
    if(name == "sensor")
    {
        static const std::vector<std::string> vision = {"camera", "depth_camera", "segmentation", "thermal_camera", "event_based_camera",
                                                        "optical_flow", "fls", "sss", "msis", "lidar"};
        const char* type = element->Attribute("type");
        const bool sees = type != nullptr && std::find(vision.begin(), vision.end(), type) != vision.end();
        return skip_.allSensors || (skip_.visionSensors && sees);
    }
    if(name == "robot" || name == "dynamic" || name == "animated" || name == "cable" || name == "glue" || name == "comm" || name == "contact")
    {
        // <contact> is also a property of a body; only the scenario-level element is an object
        const tinyxml2::XMLElement* parent = element->Parent() != nullptr ? element->Parent()->ToElement() : nullptr;
        return skip_.bodies && parent != nullptr && std::strcmp(parent->Name(), "scenario") == 0;
    }
    return false;
}

void ToolScenarioParser::Remove(tinyxml2::XMLNode* node)
{
    tinyxml2::XMLElement* child = node->FirstChildElement();
    while(child != nullptr)
    {
        tinyxml2::XMLElement* next = child->NextSiblingElement();
        if(Unwanted(child))
        {
            ++removed_[child->Name()];
            node->DeleteChild(child);
        }
        else
            Remove(child);
        child = next;
    }
}

bool ToolScenarioParser::PreProcess(tinyxml2::XMLNode* root, const std::map<std::string, std::string>& args)
{
    if(!sf::ScenarioParser::PreProcess(root, args))
        return false;
    Remove(root);
    return true;
}

std::unique_ptr<sf::SolidEntity> ToolScenarioParser::ParseSolid(tinyxml2::XMLElement* element, std::string ns, bool compoundPart)
{
    std::unique_ptr<sf::SolidEntity> solid = sf::ScenarioParser::ParseSolid(element, ns, compoundPart);
    if(solid != nullptr && element->Attribute("type", "compound") != nullptr)
    {
        unsigned int parts = 0;
        for(const char* kind : {"external_part", "internal_part"})
            for(auto* p = element->FirstChildElement(kind); p != nullptr; p = p->NextSiblingElement(kind))
                ++parts;
        partCount_[solid->GetName()] = parts;
    }
    return solid;
}

unsigned int ToolScenarioParser::PartCount(const std::string& body) const
{
    auto it = partCount_.find(body);
    return it == partCount_.end() ? 0 : it->second;
}

void ToolScenarioParser::Load(const std::string& path)
{
    const bool ok = Parse(path);
    std::string errors;
    for(const sf::ConsoleMessage& message : GetLog())
    {
        if(message.type == sf::MessageType::WARNING)
            Note("scenario warning: %s", message.text.c_str());
        else if(message.type != sf::MessageType::INFO)
            errors += "\n  " + message.text;
    }
    if(!ok)
        throw ToolError("the scenario " + path + " could not be loaded:" + errors);
    for(const auto& [kind, count] : removed_)
        Note("left out %d <%s> element(s) that this command does not use", count, kind.c_str());
}

} // namespace simtool
