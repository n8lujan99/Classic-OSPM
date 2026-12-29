using Test, LinearAlgebra, Random

# Run standalone; the production module supplies these exact support definitions.
const pc = 3.0856775814913673e16
@inline function _sincos_safe(theta::Float64)
    s, c = sincos(theta)
    return abs(s) > 1e-12 ? (s, c) : (copysign(1e-12, s), c)
end
include(joinpath(@__DIR__, "..", "OSPM", "Physics", "OSPM_Physics_ProperMotionAudit.jl"))

@testset "PM projection speed and existing LOS parity" begin
    rng = MersenneTwister(20261221)
    for _ in 1:1000
        ri = (1 + 999rand(rng)) * pc
        vr, vt, vp = 1e4 .* randn(rng, 3)
        th, ph, inclination = pi * rand(rng), 2pi * rand(rng), pi * rand(rng)
        si, ci = sincos(inclination)
        q = _pm_project_sample(ri, vr, vt, vp, th, ph, si, ci)
        st, ct = _sincos_safe(th)
        cp, sp = cos(ph), sin(ph)
        vx = vr * st * cp + vt * ct * cp - vp * sp
        vz = vr * ct - vt * st
        @test q.vlos ≈ si * vx + ci * vz rtol=1e-12 atol=1e-8
        @test q.vR^2 + q.vT^2 + q.vlos^2 ≈ vr^2 + vt^2 + vp^2 rtol=1e-12 atol=1e-8
        rev = _pm_project_sample(ri, -vr, -vt, -vp, th, ph, si, ci)
        @test rev.vR ≈ -q.vR
        @test rev.vT ≈ -q.vT
    end
end

@testset "PM windows, pair weights, output, and disabled default" begin
    mktempdir() do dir
        input = joinpath(dir, "profile.csv")
        output = joinpath(dir, "prediction.csv")
        write(input, "R_pm_pc,sky_pa_deg,sigma_pm_r_kms,sigma_pm_r_err_kms,sigma_pm_t_kms,sigma_pm_t_err_kms\n1,90,3,1,4,1\n")
        @test _pm_audit_init(2, :resolved_stars) === nothing
        let
            audit = _pm_audit_init(2, :resolved_stars; pm_mode=:diagnostic, pm_target_mode=:profile_point_windows, pm_targets_csv=input, pm_pa_deg=90.0, pm_nphi=8, pm_output=output, pm_windows_pc=(0.1,))
            @test audit isa PMAudit
            @test audit.aperture_mode === :profile_point_windows
            @test_throws ErrorException _pm_audit_init(2, :resolved_stars; pm_mode=:joint, pm_target_mode=:profile_point_windows, pm_targets_csv=input, pm_pa_deg=90.0, pm_nphi=8)
            _pm_audit_sample!(audit, 1, pc, 3000.0, 0.0, 4000.0, pi/2, pi/2, 0.0, 1.0, pc)
            _pm_audit_sample!(audit, 1, pc, 3000.0, 0.0, 4000.0, pi/2, -pi/2, 0.0, 1.0, pc)
            _pm_audit_finalize_pair!(audit, 1, 2)
            w = [0.75, 0.25]
            p = _pm_audit_prediction(audit.moments[:, 1, :], w)
            @test p.support ≈ 0.5
            @test p.mean_r ≈ 1.5
            @test p.mean_t ≈ -2.0
            @test p.sigma_r ≈ sqrt(6.75)
            @test p.sigma_t ≈ sqrt(12.0)
            @test p.covariance ≈ -9.0
            @test p.effective_columns ≈ 1.6
            @test p.positive_columns == 2
            @test _pm_audit_prediction(zeros(6, 2), w).support == 0.0
            _pm_audit_report(audit, [1, 2], w, 40.0; model_index=1)
            @test length(readlines(output)) == 2
            @test w == [0.75, 0.25]
            @test_throws ErrorException _pm_audit_report(audit, [1, 2], w, 40.0; model_index=1)
        end
    end
end

@testset "PM empirical sectors and unobserved gap" begin
    mktempdir() do dir
        input = joinpath(dir, "sectors.csv")
        output = joinpath(dir, "prediction.csv")
        write(input, "aperture_id,field_id,N_pm,R_inner_pc,R_outer_pc,R_mean_pc,PA_min_deg,PA_max_deg,PA_mean_deg,sigma_pm_r_kms,sigma_pm_r_err_kms,sigma_pm_t_kms,sigma_pm_t_err_kms\n1,1,49,1,2,1.5,80,100,90,3,1,4,1\n2,2,34,3,4,3.5,80,100,90,3,1,4,1\n")
        let
            audit = _pm_audit_init(2, :resolved_stars; pm_mode=:diagnostic, pm_target_mode=:aperture_dispersion, pm_targets_csv=input, pm_pa_deg=90.0, pm_nphi=8, pm_output=output)
            @test audit isa PMAudit
            @test audit.aperture_mode === :empirical_radial_pa_sectors
            @test sum(audit.n_pm) == 83
            @test length(audit.window_pc) == 2
            @test _pm_inside_aperture(audit, 1, 1.5, 0.0, 1.5, 90.0)
            @test !_pm_inside_aperture(audit, 1, 2.0, 0.0, 2.0, 90.0)
            @test !_pm_inside_aperture(audit, 1, 1.5, 0.0, 1.5, 270.0)
            for (radius, phi) in ((1.5, pi/2), (1.5, -pi/2), (2.5, pi/2), (1.5, pi/4), (3.5, pi/2))
                _pm_audit_sample!(audit, 1, radius * pc, 3000.0, 0.0, 4000.0, pi/2, phi, 0.0, 1.0, radius * pc)
            end
            @test audit.moments[1, :, 1] == [1.0, 1.0]
            _pm_audit_finalize_pair!(audit, 1, 5)
            @test audit.moments[1, :, 2] ≈ [0.2, 0.2]
            _pm_audit_report(audit, [1, 2], [0.75, 0.25], 40.0; model_index=1)
            @test length(readlines(output)) == 3
            @test occursin("empirical_radial_pa_sectors,1,1,49", readlines(output)[2])
            # A sector table cannot be read as a profile-point table.
            @test_throws ErrorException _pm_audit_init(2, :resolved_stars; pm_mode=:diagnostic, pm_target_mode=:profile_point_windows, pm_targets_csv=input, pm_pa_deg=90.0, pm_nphi=8)
        end
    end
end
