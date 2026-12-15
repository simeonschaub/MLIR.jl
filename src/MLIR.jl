module MLIR

using Preferences
using ScopedValues
using MLIR_jll: MLIR_jll
using Libdl
using CEnum: CEnum

# the version of MLIR_jll's library, which is registered as `:jll` (see `__init__`)
const MLIR_VERSION = ScopedValue(
    VersionNumber(@load_preference("MLIR_VERSION", Base.libllvm_version_string))
)

# the versions of MLIR that MLIR.jl has bindings for: of the C API (`src/API/N`), and of
# the dialects (`src/Dialects/N`), which can be older. libraries of newer versions need
# bindings of their own for the C API, and use the newest dialect bindings.
function version_dirs(dir)
    names = filter(readdir(dir)) do name
        all(isdigit, name) && isdir(joinpath(dir, name))
    end
    versions = map(name -> parse(Int, name), names)
    return sort!(versions)
end
const API_VERSIONS = version_dirs(joinpath(@__DIR__, "API"))
const DIALECT_VERSIONS = version_dirs(joinpath(@__DIR__, "Dialects"))
const MLIR_VERSION_MIN = VersionNumber(first(API_VERSIONS))
const MLIR_VERSION_MAX = VersionNumber(last(API_VERSIONS))
const DIALECTS_VERSION_MAX = VersionNumber(last(DIALECT_VERSIONS))

struct MLIRException <: Exception
    msg::String
end

Base.showerror(io::IO, err::MLIRException) = print(io, err.msg)

include("library.jl")
include("API/API.jl")
include("IR/IR.jl")
include("Dialects/Dialects.jl")

# MLIR_jll's library, built against Julia's LLVM, registered as `:jll`. It is what MLIR.jl
# uses when no other library is loaded, or before any contexts exist.
function __init__()
    return register_library!(:jll, MLIR_jll.mlir_c_path; version=MLIR_VERSION[])
end

end # module MLIR
