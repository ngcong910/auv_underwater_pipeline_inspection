// Shared helpers of auv_sim_tool: arguments, CSV, JSON, PNG, log output and scenario loading.
#pragma once

#include <StonefishCommon.h>
#include <core/ScenarioParser.h>

#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace simtool
{

/// Wrong input or a failed run. The message is printed as one line and the program ends with an error code.
struct ToolError : std::runtime_error
{
    using std::runtime_error::runtime_error;
};

/// printf-style formatting into a std::string.
std::string Format(const char* format, ...);

// ---------------------------------------------------------------------------------------------------------
// Output. The library prints its log with printf. It is sent to stderr, stdout carries only our own results.
// ---------------------------------------------------------------------------------------------------------

/// Sends everything the library prints to stderr and keeps the real stdout for Out(). Call once, first.
void SplitLibraryLog();
/// Prints to the real stdout and flushes.
void Out(const char* format, ...);
/// Prints a message of this tool to stderr.
void Note(const char* format, ...);
/// Ends the process at once with the given exit code, without running library destructors.
[[noreturn]] void ExitNow(int code);

// ---------------------------------------------------------------------------------------------------------
// Command line: "--name value" pairs and "--flag" switches
// ---------------------------------------------------------------------------------------------------------

class Args
{
public:
    /// Unknown names, missing values and repeated options are errors.
    Args(int argc, char** argv, int first, const std::vector<std::string>& valueOptions, const std::vector<std::string>& flags);

    bool Has(const std::string& name) const;
    bool Flag(const std::string& name) const { return Has(name); }
    std::string Str(const std::string& name) const;                               ///< required option
    std::string Str(const std::string& name, const std::string& fallback) const;
    double Num(const std::string& name, double fallback, double lowest, double highest) const;
    int Int(const std::string& name, int fallback, int lowest, int highest) const;
    std::string Choice(const std::string& name, const std::string& fallback, const std::vector<std::string>& allowed) const;

private:
    std::map<std::string, std::string> values_;
};

/// Strict number parsing: the whole text must be one finite number.
bool ParseNumber(const std::string& text, double& value);

// ---------------------------------------------------------------------------------------------------------
// Files
// ---------------------------------------------------------------------------------------------------------

bool FileExists(const std::string& path);
void MakeDirectory(const std::string& path);
/// Stonefish glues file names to the data directory, so it needs forward slashes and one at the end.
std::string DataDirectory(const std::string& path);
/// Accepts a scenario path relative to the working directory or to the data directory.
std::string ScenarioPath(const std::string& path, const std::string& dataDir);

/// CSV file with a header row. Lines starting with '#' and empty lines are skipped.
class CsvTable
{
public:
    static CsvTable Read(const std::string& path);

    size_t Rows() const { return rows_.size(); }
    const std::vector<std::string>& Header() const { return header_; }
    bool HasColumn(const std::string& name) const;
    void Require(const std::vector<std::string>& columns) const;
    const std::string& Text(size_t row, const std::string& column) const;
    double Number(size_t row, const std::string& column) const;
    /// Value of an optional column, or the fallback when the column is missing or the cell is empty.
    double Number(size_t row, const std::string& column, double fallback) const;
    std::string Text(size_t row, const std::string& column, const std::string& fallback) const;
    /// "file.csv line 12", for error messages.
    std::string Where(size_t row) const;

private:
    size_t Column(const std::string& name) const;

    std::string path_;
    std::vector<std::string> header_;
    std::vector<std::vector<std::string>> rows_;
    std::vector<int> lines_;
};

/// Writes a CSV file with LF line endings on every platform.
class CsvWriter
{
public:
    /// With append = true an existing file with the same header is continued.
    CsvWriter(const std::string& path, const std::vector<std::string>& header, bool append = false);
    ~CsvWriter();
    CsvWriter(const CsvWriter&) = delete;
    CsvWriter& operator=(const CsvWriter&) = delete;

    CsvWriter& Text(const std::string& value);
    CsvWriter& Num(double value, int digits = 9);
    CsvWriter& Empty();
    void EndRow();
    void Flush();
    void Close();

private:
    void Separator();

    std::string path_;
    std::FILE* file_ = nullptr;
    size_t columns_ = 0;
    size_t cell_ = 0;
};

void WriteTextFile(const std::string& path, const std::string& text);

// ---------------------------------------------------------------------------------------------------------
// JSON fragments
// ---------------------------------------------------------------------------------------------------------

std::string JsonStr(const std::string& value);
std::string JsonNum(double value, int digits = 9);                                ///< null for NaN and infinity
std::string JsonVec(const sf::Vector3& v);
std::string JsonMat(const sf::Matrix3& m);

// ---------------------------------------------------------------------------------------------------------
// PNG
// ---------------------------------------------------------------------------------------------------------

/// Writes an 8-bit RGB image without loss. Safe to call from several threads. Throws ToolError on failure.
void WritePngRgb(const std::string& path, const uint8_t* rgb, int width, int height);

// ---------------------------------------------------------------------------------------------------------
// Poses
// ---------------------------------------------------------------------------------------------------------

/// Body to world transform from NED position [m] and roll, pitch, yaw [rad]: R = Rz(yaw) Ry(pitch) Rx(roll).
sf::Transform MakePose(double x, double y, double z, double roll, double pitch, double yaw);
void RollPitchYaw(const sf::Matrix3& r, double& roll, double& pitch, double& yaw);

// ---------------------------------------------------------------------------------------------------------
// Scenario loading
// ---------------------------------------------------------------------------------------------------------

/// Static bodies that can be hidden when they are far away. The library has no culling: every body is drawn in every
/// pass, for every camera, sonar and shadow map. Planes and terrains are never hidden.
class StaticBodies
{
public:
    void Collect(sf::SimulationManager& sim);
    /// Hides the bodies outside the sphere. Radius 0 shows everything. Must run where the drawing list is made.
    void ShowWithin(const sf::Vector3& centre, double radius) const;

private:
    struct Box
    {
        sf::Entity* entity;
        sf::Vector3 low, high;
    };
    std::vector<Box> boxes_;
};

/// Older builds of the library ignore STONEFISH_SHADER_PATH. Throws ToolError when the folder really used is another one.
void CheckShaderFolder(const std::string& used);

/// Scenario parser that can leave out elements a command cannot use.
class ToolScenarioParser : public sf::ScenarioParser
{
public:
    struct Skip
    {
        bool lights = false;        ///< <light>
        bool visionSensors = false; ///< cameras and sonars
        bool allSensors = false;    ///< every <sensor>
        bool bodies = false;        ///< <robot>, <dynamic>, <animated>, <cable>, <glue>, <comm>, <contact>
    };

    ToolScenarioParser(sf::SimulationManager* sm, Skip skip);

    /// Parses the file, prints warnings, and throws ToolError with the parser messages on failure.
    void Load(const std::string& path);

    /// Number of parts of a compound body, 0 if it is not a compound (the library has no accessor for this).
    unsigned int PartCount(const std::string& body) const;

protected:
    bool PreProcess(tinyxml2::XMLNode* root, const std::map<std::string, std::string>& args) override;
    std::unique_ptr<sf::SolidEntity> ParseSolid(tinyxml2::XMLElement* element, std::string ns, bool compoundPart) override;

private:
    void Remove(tinyxml2::XMLNode* node);
    bool Unwanted(const tinyxml2::XMLElement* element) const;

    Skip skip_;
    std::map<std::string, int> removed_;
    std::map<std::string, unsigned int> partCount_;
};

// ---------------------------------------------------------------------------------------------------------
// Commands, one per source file. Each returns the exit code of the program.
// ---------------------------------------------------------------------------------------------------------

int RunDynamics(int argc, char** argv);
int RunCapture(int argc, char** argv);
int RunBench(int argc, char** argv);
int RunView(int argc, char** argv);
void PrintDynamicsHelp();
void PrintCaptureHelp();
void PrintBenchHelp();
void PrintViewHelp();

} // namespace simtool
