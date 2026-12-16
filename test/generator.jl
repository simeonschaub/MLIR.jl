# Tests of MLIRGenerator. MLIR.jl itself, tested by the other files, is the MLIRGenerator binding of `MLIR_jll` as a
# precompiled package with a library set at runtime. This file tests what it does not cover: a binding outside a package,
# and a library referred to through the name of the root module (like `Reactant.libReactantExtra` in Reactant.jl).
using Test
using MLIRGenerator
import MLIR_jll

module ScriptMLIR
libmlir = ""  # non-constant, set below before the first call

module API
using MLIRGenerator: @include_mlir_api
@include_mlir_api libmlir = ScriptMLIR.libmlir version = Base.libllvm_version
end

using MLIRGenerator: @include_mlir_ir
@include_mlir_ir

module Dialects
using MLIRGenerator: @include_mlir_dialects
@include_mlir_dialects version = Base.libllvm_version
end
end

Core.eval(ScriptMLIR, :(libmlir = $(MLIR_jll.get_mlir_c_path())))

# Bindings that a package ships, like those of a library with C API of its own: the ones of this version of MLIR and
# a function that they don't have.
const CUSTOM_BINDINGS = joinpath(mktempdir(), "libMLIR_custom.jl")
write(
    CUSTOM_BINDINGS,
    read(MLIRGenerator.srcdir("API", string(Base.libllvm_version.major), "libMLIR_h.jl"), String),
    """
    function customContextCreate()
        @ccall mlir_c.mlirContextCreate()::MlirContext
    end
    """,
)

# older wrappers than the library, where there are any that the tests below work with
const OLDER_DIALECTS = Base.libllvm_version >= v"17" ? VersionNumber(Base.libllvm_version.major - 1) : Base.libllvm_version

@eval module CustomMLIR
import MLIR_jll

module API
using MLIRGenerator: @include_mlir_api
@include_mlir_api libmlir = MLIR_jll.mlir_c version = Base.libllvm_version bindings = $CUSTOM_BINDINGS
end

using MLIRGenerator: @include_mlir_ir
@include_mlir_ir

module Dialects
using MLIRGenerator: @include_mlir_dialects
@include_mlir_dialects version = $OLDER_DIALECTS
end
end

# port of `ir.jl` and `runtests.jl` for any generated binding `MLIR`
function test_ir(MLIR::Module)
    IR, API, arith, builtin = MLIR.IR, MLIR.API, MLIR.Dialects.arith, MLIR.Dialects.builtin
    version = API.MLIR_VERSION

    @testset "MlirStringRef conversion" begin
        s = "mlir 😄 α γ 🍕"
        ms = Base.unsafe_convert(API.MlirStringRef, s)
        @test s == unsafe_string(Ptr{Cchar}(ms.data), ms.length)
    end

    @testset "show" begin
        ctx = IR.Context()
        IR.activate(ctx)
        dialect = IR.get_or_load_dialect!(IR.DialectHandle(:llvm))
        @test sprint(show, dialect) == "Dialect(\"llvm\")"
        IR.deactivate(ctx)
        IR.dispose(ctx)
    end

    @testset "operation introspection" begin
        ctx = IR.Context()
        IR.activate(ctx)
        IR.get_or_load_dialect!(IR.DialectHandle(:linalg))
        version >= v"15" && IR.load_all_available_dialects()
        op = arith.constant(; value=true, result=IR.Type(Bool))
        @test IR.name(op) == "arith.constant"
        @test IR.dialect(op) === :arith
        @test IR.isbool(IR.getattr(op, "value"))
        IR.deactivate(ctx)
        IR.dispose(ctx)
    end

    @testset "Module construction from operation" begin
        ctx = IR.Context()
        IR.activate(ctx)
        op = version >= v"15" ? builtin.module_(; bodyRegion=IR.Region()) : builtin.module_(; body=IR.Region())
        mod = IR.Module(op)
        @test IR.name(IR.Operation(mod)) == "builtin.module"
        @test_throws UndefRefError IR.Module(arith.constant(; value=true, result=IR.Type(Bool)))
        IR.deactivate(ctx)
        IR.dispose(ctx)
    end

    @testset "Iterators" begin
        ctx = IR.Context()
        IR.activate(ctx)
        IR.load_all_available_dialects()
        IR.get_or_load_dialect!(IR.DialectHandle(:func))
        mod = parse(IR.Module, """
            module {
                func.func @f() {
                    return
                }
            }
            """)
        ops = collect(IR.body(mod))
        @test ops isa Vector{IR.Operation}
        @test length(ops) == 1
        regions = collect(only(ops))
        @test regions isa Vector{IR.Region}
        @test length(regions) == 1
        blocks = collect(only(regions))
        @test blocks isa Vector{IR.Block}
        @test length(blocks) == 1
        IR.deactivate(ctx)
        IR.dispose(ctx)
    end
end

@testset "MLIRGenerator" begin
    @testset "script binding" begin
        @test ScriptMLIR.API.MLIR_VERSION == Base.libllvm_version
        holder = getfield(ScriptMLIR.Dialects, Symbol(:v, Base.libllvm_version.major))
        @test ScriptMLIR.Dialects.arith === holder.arith
        test_ir(ScriptMLIR)
    end

    @testset "custom bindings" begin
        @test CustomMLIR.API.MLIR_VERSION == Base.libllvm_version
        @test CustomMLIR.Dialects.DIALECTS_VERSION == VersionNumber(OLDER_DIALECTS.major)
        holder = getfield(CustomMLIR.Dialects, Symbol(:v, OLDER_DIALECTS.major))
        @test CustomMLIR.Dialects.arith === holder.arith

        # a function that only the custom bindings have
        ref = CustomMLIR.API.customContextCreate()
        @test ref isa CustomMLIR.API.MlirContext
        ctx = CustomMLIR.IR.Context(ref)
        CustomMLIR.IR.activate(ctx)
        CustomMLIR.IR.load_all_available_dialects()
        op = CustomMLIR.Dialects.arith.constant(; value=true, result=CustomMLIR.IR.Type(Bool))
        @test CustomMLIR.IR.name(op) == "arith.constant"
        @test occursin("arith.constant", sprint(show, op))
        CustomMLIR.IR.deactivate(ctx)
        CustomMLIR.IR.dispose(ctx)

        # the bindings don't have to be of a version that MLIRGenerator ships
        mod = Module(:API)
        ex = macroexpand(
            mod, :($MLIRGenerator.@include_mlir_api libmlir = "x" version = v"99" bindings = $CUSTOM_BINDINGS)
        )
        @test occursin("libMLIR_custom.jl", string(ex))
        @test any(arg -> arg == :(const MLIR_VERSION = $(v"99")), ex.args)
    end

    @testset "dialect versions" begin
        versions = MLIRGenerator.available_versions("Dialects")
        @test MLIRGenerator.dialects_version(first(versions)) == first(versions)
        @test MLIRGenerator.dialects_version(last(versions)) == last(versions)
        # only the major version counts
        @test MLIRGenerator.dialects_version(VersionNumber(last(versions).major, 1, 8)) == last(versions)
        # a library newer than the wrappers uses the newest ones
        @test MLIRGenerator.dialects_version(v"99") == last(versions)
        @test_throws "no dialect wrappers for MLIR 1," MLIRGenerator.dialects_version(v"1")

        @test MLIR.Dialects.DIALECTS_VERSION == VersionNumber(Base.libllvm_version.major)
        @test ScriptMLIR.Dialects.DIALECTS_VERSION == VersionNumber(Base.libllvm_version.major)
    end

    @testset "library version" begin
        path = MLIR_jll.get_mlir_c_path()
        # LLVM 16 added `LLVMGetVersion`
        can_tell = Base.libllvm_version >= v"16"
        if can_tell
            @test MLIRGenerator.library_version(path).major == Base.libllvm_version.major
        else
            @test MLIRGenerator.library_version(path) === nothing
        end
        @test MLIRGenerator.library_version("") === nothing
        @test MLIRGenerator.library_version("libdoesnotexist") === nothing

        # the library a name refers to, as far as it is known when the macro is expanded
        @test MLIRGenerator.lib_value(@__MODULE__, "x") == "x"
        @test MLIRGenerator.lib_value(ScriptMLIR.API, :(ScriptMLIR.libmlir)) == path
        @test MLIRGenerator.lib_value(ScriptMLIR.API, :(ScriptMLIR.nolib)) === nothing
        @test MLIRGenerator.lib_value(ScriptMLIR.API, :(NoModule.lib)) === nothing

        mod = Module(:API)
        wrong = VersionNumber(Base.libllvm_version.major + 1)
        ex = :($MLIRGenerator.@include_mlir_api libmlir = $path version = $wrong bindings = $CUSTOM_BINDINGS)
        if can_tell
            @test_throws "reports that it was built from LLVM $(Base.libllvm_version.major)" macroexpand(mod, ex)
        else
            @test macroexpand(mod, ex) isa Expr
        end
    end

    @testset "several bindings in one task" begin
        ctx = MLIR.IR.Context()
        MLIR.IR.activate(ctx)
        sctx = ScriptMLIR.IR.Context()
        ScriptMLIR.IR.activate(sctx)
        @test MLIR.IR.current_context() === ctx
        @test ScriptMLIR.IR.current_context() === sctx
        ScriptMLIR.IR.deactivate(sctx)
        ScriptMLIR.IR.dispose(sctx)
        @test !ScriptMLIR.IR.has_context()
        @test MLIR.IR.current_context() === ctx
        MLIR.IR.deactivate(ctx)
        MLIR.IR.dispose(ctx)
    end

    @testset "macro errors" begin
        expand(ex) = macroexpand(@__MODULE__, ex)
        @test_throws "inside a module named `API`" expand(:(@include_mlir_api libmlir = "x" version = v"21"))
        @test_throws "needs a module `API`" expand(:(@include_mlir_ir))
        @test !isempty(MLIRGenerator.available_versions())

        mod = Module(:API)
        @test_throws "no bindings for MLIR 99" macroexpand(mod, :($MLIRGenerator.@include_mlir_api libmlir = "x" version = v"99"))
        @test_throws "missing argument `libmlir" macroexpand(mod, :($MLIRGenerator.@include_mlir_api version = v"21"))
        @test_throws "not defined" macroexpand(mod, :($MLIRGenerator.@include_mlir_api libmlir = nolib version = v"21"))
        @test_throws "dotted path" macroexpand(mod, :($MLIRGenerator.@include_mlir_api libmlir = f() version = v"21"))
        @test_throws "given more than once" macroexpand(
            mod, :($MLIRGenerator.@include_mlir_api libmlir = "x" version = v"21" version = v"21")
        )
        @test_throws "does not exist" macroexpand(
            mod, :($MLIRGenerator.@include_mlir_api libmlir = "x" version = v"21" bindings = "nofile.jl")
        )
        @test_throws "must be the path of a file" macroexpand(
            mod, :($MLIRGenerator.@include_mlir_api libmlir = "x" version = v"21" bindings = 1)
        )

        # wrappers newer than the library
        newer = VersionNumber(Base.libllvm_version.major + 1)
        @test_throws "requested, but `API` is bound to" macroexpand(
            ScriptMLIR.Dialects, :($MLIRGenerator.@include_mlir_dialects version = $newer)
        )
        @test_throws "unknown argument `libmlir`" macroexpand(
            ScriptMLIR.Dialects, :($MLIRGenerator.@include_mlir_dialects libmlir = "x")
        )
    end
end
