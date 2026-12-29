# ========================================================================================================================
# OSPM_Physics_ProperMotionAudit.jl — config-controlled sky-plane velocity moments.
# Profile-point windows and empirical radial/PA sectors are diagnostic approximations, not exact HST exposure masks.
# Only joint mode supplies a weight objective. Profile windows are diagnostic only.
# ========================================================================================================================

struct PMAudit
    pm_mode::Symbol
    aperture_mode::Symbol
    galaxy_pa_deg::Float64
    profile_row::Vector{Int}
    field_id::Vector{Int}
    n_pm::Vector{Int}
    r_inner_pc::Vector{Float64}
    r_outer_pc::Vector{Float64}
    pa_min_deg::Vector{Float64}
    pa_max_deg::Vector{Float64}
    r_pc::Vector{Float64}
    pa_deg::Vector{Float64}
    x_pc::Vector{Float64}
    y_pc::Vector{Float64}
    window_pc::Vector{Float64}
    observed_r::Vector{Float64}
    observed_r_err::Vector{Float64}
    observed_t::Vector{Float64}
    observed_t_err::Vector{Float64}
    min_r_pc::Float64
    max_r_pc::Float64
    output_path::String
    moments::Array{Float64,3}
end

function _pm_audit_init(Norbit::Int, losvd_mode::Symbol; pm_mode=:off, pm_target_mode=:aperture_dispersion, pm_targets_csv=nothing, pm_pa_deg=nothing, pm_nphi=0, pm_output=nothing, pm_windows_pc=(10.0, 20.0, 40.0))
    active = Symbol(pm_mode)
    active === :off && return nothing
    active in (:diagnostic, :joint) || error("Unknown proper motion mode: $active")
    target = Symbol(pm_target_mode)
    sector_mode = target === :aperture_dispersion
    sector_mode || (active === :diagnostic && target === :profile_point_windows) || error("Invalid PM target mode for $active")
    Norbit > 0 && iseven(Norbit) || error("PM requires paired orbit columns")
    losvd_mode === :resolved_stars || error("PM requires the resolved-star CPU projection")
    pm_nphi isa Integer && 1 <= pm_nphi <= 64 || error("Invalid PM azimuth projection count")
    pm_targets_csv isa AbstractString || error("Missing PM target CSV")
    input = String(pm_targets_csv)
    isfile(input) || error("PM audit input not found: $input")
    output = isnothing(pm_output) ? "" : String(pm_output)
    !isempty(output) && ispath(output) && error("PM audit refuses to overwrite: $output")
    pm_pa_deg isa Real && isfinite(pm_pa_deg) || error("Invalid PM galaxy position angle")
    pa = Float64(pm_pa_deg)
    widths = sector_mode ? [NaN] : Float64[width for width in pm_windows_pc]
    sector_mode || (!isempty(widths) && all(x -> isfinite(x) && x > 0.0, widths)) || error("PM audit windows must be positive")
    lines = filter(x -> !isempty(strip(x)), readlines(input))
    length(lines) >= 2 || error("Empty PM audit input")
    header = strip.(split(replace(lines[1], '\ufeff' => ""), ','))
    allunique(header) || error("Duplicate PM target columns")
    fields = sector_mode ? ["aperture_id", "field_id", "N_pm", "R_inner_pc", "R_outer_pc", "R_mean_pc", "PA_min_deg", "PA_max_deg", "PA_mean_deg", "sigma_pm_r_kms", "sigma_pm_r_err_kms", "sigma_pm_t_kms", "sigma_pm_t_err_kms"] : ["R_pm_pc", "sky_pa_deg", "sigma_pm_r_kms", "sigma_pm_r_err_kms", "sigma_pm_t_kms", "sigma_pm_t_err_kms"]
    indices = [findfirst(==(name), header) for name in fields]
    any(isnothing, indices) && error("PM audit input requires columns: $(join(fields, ", "))")
    row_ids, field_ids, n_pm = Int[], Int[], Int[]
    r_inner, r_outer, pa_min, pa_max = Float64[], Float64[], Float64[], Float64[]
    r_pc, pa_deg, x_pc, y_pc, window_pc = Float64[], Float64[], Float64[], Float64[], Float64[]
    observed_r, observed_r_err, observed_t, observed_t_err = Float64[], Float64[], Float64[], Float64[]
    for (row, line) in enumerate(lines[2:end])
        parts = split(line, ',')
        length(parts) == length(header) || error("Malformed PM audit row $row")
        if sector_mode
            aid, fid, count_pm = [parse(Int, strip(parts[j])) for j in indices[1:3]]
            rlo, rhi, R, alo, ahi, angle, sr, er, st, et = [parse(Float64, strip(parts[j])) for j in indices[4:end]]
            aid > 0 && fid > 0 && count_pm >= 2 && !(aid in row_ids) || error("Invalid/duplicate PM aperture ID or membership count")
            all(isfinite, (rlo, rhi, alo, ahi)) && 0 <= rlo < rhi && rlo <= R <= rhi && 0 <= alo < ahi < 360 && ahi - alo < 180 && alo <= angle <= ahi || error("Invalid/nonlocal PM sector $aid")
        else
            R, angle, sr, er, st, et = [parse(Float64, strip(parts[j])) for j in indices]
            aid, fid, count_pm = row, 0, 0
            rlo, rhi, alo, ahi = NaN, NaN, NaN, NaN
        end
        all(isfinite, (R, angle, sr, er, st, et)) && R > 0 && sr >= 0 && st >= 0 && er > 0 && et > 0 || error("Invalid PM audit row $row")
        for width in widths
            push!(row_ids, aid)
            push!(field_ids, fid)
            push!(n_pm, count_pm)
            push!(r_inner, rlo)
            push!(r_outer, rhi)
            push!(pa_min, alo)
            push!(pa_max, ahi)
            push!(r_pc, R)
            push!(pa_deg, angle)
            push!(x_pc, R * cosd(angle - pa))
            push!(y_pc, R * sind(angle - pa))
            push!(window_pc, width)
            push!(observed_r, sr)
            push!(observed_r_err, er)
            push!(observed_t, st)
            push!(observed_t_err, et)
        end
    end
    if sector_mode
        for i in eachindex(row_ids), j in (i+1):length(row_ids)
            max(r_inner[i], r_inner[j]) < min(r_outer[i], r_outer[j]) && max(pa_min[i], pa_min[j]) < min(pa_max[i], pa_max[j]) && error("Overlapping PM sectors")
        end
    end
    mode = sector_mode ? :empirical_radial_pa_sectors : :profile_point_windows
    min_r = sector_mode ? minimum(r_inner) : max(0.0, minimum(r_pc .- window_pc))
    max_r = sector_mode ? maximum(r_outer) : maximum(r_pc .+ window_pc)
    println("[PM AUDIT SETUP] mode=", mode, " pm_mode=", active, " N_profile_rows=", length(lines) - 1, " windows_pc=", join(widths, ","), " position_angle_deg=", pa, " N_orbit_columns=", Norbit, " N_pm=", sum(n_pm))
    return PMAudit(active, mode, pa, row_ids, field_ids, n_pm, r_inner, r_outer, pa_min, pa_max, r_pc, pa_deg, x_pc, y_pc, window_pc, observed_r, observed_r_err, observed_t, observed_t_err, min_r, max_r, output, zeros(Float64, 6, length(row_ids), Norbit))
end

# Same projected axes as _project_axisym_sample_full. Position angle increases
# from +xsky toward +ysky by the audit convention. Velocities are returned in m/s.
@inline function _pm_project_sample(ri::Float64, vr::Float64, vtheta::Float64, vphi::Float64, theta::Float64, phi::Float64, sini::Float64, cosi::Float64)
    st, ct = _sincos_safe(theta)
    cp, sp = cos(phi), sin(phi)
    x = ri * st * cp
    y = ri * st * sp
    z = ri * ct
    vx = vr * st * cp + vtheta * ct * cp - vphi * sp
    vy = vr * st * sp + vtheta * ct * sp + vphi * cp
    vz = vr * ct - vtheta * st
    xsky = y
    ysky = cosi * x - sini * z
    Rproj = hypot(xsky, ysky)
    vxs = vy
    vys = cosi * vx - sini * vz
    vlos = sini * vx + cosi * vz
    if Rproj <= 0.0
        return (xsky=xsky, ysky=ysky, vlos=vlos, vR=NaN, vT=NaN)
    end
    vR = (xsky * vxs + ysky * vys) / Rproj
    vT = (-ysky * vxs + xsky * vys) / Rproj
    return (xsky=xsky, ysky=ysky, vlos=vlos, vR=vR, vT=vT)
end

# PA is measured from +xsky toward +ysky relative to the configured major axis.
@inline function _pm_inside_aperture(audit::PMAudit, j::Int, x::Float64, y::Float64, R_pc::Float64, pa_deg::Float64)
    if audit.aperture_mode === :empirical_radial_pa_sectors
        return audit.r_inner_pc[j] <= R_pc < audit.r_outer_pc[j] && audit.pa_min_deg[j] <= pa_deg <= audit.pa_max_deg[j]
    end
    dx, dy = x - audit.x_pc[j], y - audit.y_pc[j]
    return dx * dx + dy * dy <= audit.window_pc[j]^2
end

# Moment order: occupancy, radial/tangential first moments, radial/tangential
# uncentered second moments, and cross moment. Accumulate prograde only; the
# production azimuth/reflection projection uses full time reversal for its pair.
@inline function _pm_audit_sample!(audit::PMAudit, col::Int, ri::Float64, vr::Float64, vtheta::Float64, vphi::Float64, theta::Float64, phi::Float64, sini::Float64, cosi::Float64, Rproj::Float64)
    Rp = Rproj / pc
    audit.min_r_pc <= Rp <= audit.max_r_pc || return nothing
    p = _pm_project_sample(ri, vr, vtheta, vphi, theta, phi, sini, cosi)
    isfinite(p.vR) && isfinite(p.vT) || return nothing
    x = p.xsky / pc
    y = p.ysky / pc
    vR = p.vR / 1000.0
    vT = p.vT / 1000.0
    R_pc = hypot(x, y)
    pa_deg = audit.aperture_mode === :empirical_radial_pa_sectors ? mod(rad2deg(atan(y, x)) + audit.galaxy_pa_deg, 360.0) : NaN
    @inbounds for j in eachindex(audit.window_pc)
        _pm_inside_aperture(audit, j, x, y, R_pc, pa_deg) || continue
        audit.moments[1, j, col] += 1.0
        audit.moments[2, j, col] += vR
        audit.moments[3, j, col] += vT
        audit.moments[4, j, col] += vR * vR
        audit.moments[5, j, col] += vT * vT
        audit.moments[6, j, col] += vR * vT
    end
    return nothing
end

function _pm_audit_finalize_pair!(audit::PMAudit, col_pro::Int, n_samples::Int)
    n_samples > 0 || error("Cannot normalize an empty PM orbit")
    isodd(col_pro) || error("PM audit expects the first column of an orbit pair")
    @inbounds for j in eachindex(audit.window_pc), k in 1:6
        value = audit.moments[k, j, col_pro] / n_samples
        audit.moments[k, j, col_pro] = value
        audit.moments[k, j, col_pro + 1] = k in (2, 3) ? -value : value
    end
    return nothing
end

function _pm_audit_prediction(moments::AbstractMatrix{Float64}, w::AbstractVector{Float64})
    size(moments, 1) == 6 && size(moments, 2) == length(w) || error("PM moment/weight mismatch")
    all(isfinite, w) && all(>=(0.0), w) || error("PM audit requires finite nonnegative fitted weights")
    stats = _pm_centered_stats(moments * w)
    contrib = view(moments, 1, :) .* w
    neff = stats.support > 0 ? stats.support^2 / sum(abs2, contrib) : 0.0
    return merge(stats, (effective_columns=neff, positive_columns=count(>(0.0), contrib)))
end

function _pm_centered_stats(totals)
    all(isfinite, totals) || error("Nonfinite PM moments")
    P = totals[1]
    P > 0.0 || return (support=0.0, mean_r=NaN, mean_t=NaN, sigma_r=NaN, sigma_t=NaN, covariance=NaN)
    mean_r, mean_t = totals[2] / P, totals[3] / P
    var_r = totals[4] / P - mean_r^2
    var_t = totals[5] / P - mean_t^2
    # Only clip roundoff at zero, never model variances that are materially negative.
    tol = 100.0 * eps(Float64) * max(1.0, abs(totals[4] / P), abs(totals[5] / P))
    var_r >= -tol && var_t >= -tol || error("PM moments imply a negative variance")
    return (support=P, mean_r=mean_r, mean_t=mean_t, sigma_r=sqrt(max(0.0, var_r)), sigma_t=sqrt(max(0.0, var_t)), covariance=totals[6] / P - mean_r * mean_t)
end

function _pm_audit_report(audit::PMAudit, successful_columns::Vector{Int}, w::Vector{Float64}, chi2_losvd::Float64; model_index::Int)
    length(successful_columns) == length(w) || error("PM audit successful-column/weight mismatch")
    !isempty(audit.output_path) && ispath(audit.output_path) && error("PM audit refuses to overwrite $(audit.output_path)")
    predictions = [_pm_audit_prediction(audit.moments[:, j, successful_columns], w) for j in eachindex(audit.window_pc)]
    isempty(audit.output_path) && return predictions
    mkpath(dirname(abspath(audit.output_path)))
    flags = Base.Filesystem.JL_O_WRONLY | Base.Filesystem.JL_O_CREAT | Base.Filesystem.JL_O_EXCL
    io = Base.Filesystem.open(audit.output_path, flags, 0o600)
    try
        println(io, "model_index,chi2_losvd,profile_row,R_pm_pc,sky_pa_deg,window_radius_pc,observed_sigma_r_kms,observed_sigma_r_err_kms,observed_sigma_t_kms,observed_sigma_t_err_kms,model_mean_r_kms,model_mean_t_kms,model_sigma_r_kms,model_sigma_t_kms,model_cov_rt_kms2,model_light_fraction,effective_orbit_columns,positive_orbit_columns,aperture_mode,aperture_id,field_id,N_pm,R_inner_pc,R_outer_pc,PA_min_deg,PA_max_deg")
        for j in eachindex(predictions)
            p = predictions[j]
            println(io, join((model_index, chi2_losvd, audit.profile_row[j], audit.r_pc[j], audit.pa_deg[j], audit.window_pc[j], audit.observed_r[j], audit.observed_r_err[j], audit.observed_t[j], audit.observed_t_err[j], p.mean_r, p.mean_t, p.sigma_r, p.sigma_t, p.covariance, p.support, p.effective_columns, p.positive_columns, audit.aperture_mode === :profile_point_windows ? "profile_point_window" : string(audit.aperture_mode), audit.aperture_mode === :empirical_radial_pa_sectors ? audit.profile_row[j] : 0, audit.field_id[j], audit.n_pm[j], audit.r_inner_pc[j], audit.r_outer_pc[j], audit.pa_min_deg[j], audit.pa_max_deg[j]), ","))
            println("[PM AUDIT PREDICTION] i=", model_index, " profile_row=", audit.profile_row[j], " R_pc=", audit.r_pc[j], " sky_pa_deg=", audit.pa_deg[j], " window_radius_pc=", audit.window_pc[j], " aperture_mode=", audit.aperture_mode, " N_pm=", audit.n_pm[j], " sigma_R_kms=", p.sigma_r, " sigma_T_kms=", p.sigma_t, " support=", p.support, " effective_columns=", p.effective_columns)
        end
    finally
        close(io)
    end
    println("[PM AUDIT COMPLETE] i=", model_index, " chi2_losvd=", chi2_losvd, " pm_mode=", audit.pm_mode, " output=", audit.output_path)
    return predictions
end

# Prepare once after coverage filtering. The last dimension follows solver weight order.
struct PMFitData
    moments::Array{Float64,3}
    aperture_ids::Vector{Int}
    observed::Vector{Float64}
    errors::Vector{Float64}
end

_pm_fit_data(::Nothing, successful_columns) = nothing

function _pm_fit_data(audit::PMAudit, successful_columns::AbstractVector{<:Integer})
    audit.pm_mode === :joint || return nothing
    return _pm_compact_fit(audit, successful_columns)
end

function _pm_compact_fit(audit::PMAudit, successful_columns::AbstractVector{<:Integer})
    audit.aperture_mode === :empirical_radial_pa_sectors || error("Joint PM requires disjoint sectors")
    !isempty(successful_columns) && allunique(successful_columns) || error("Empty or duplicate PM columns")
    all(c -> 1 <= c <= size(audit.moments, 3), successful_columns) || error("Invalid PM column index")
    moments = audit.moments[:, :, successful_columns]
    all(isfinite, moments) || error("Nonfinite PM orbit moments")
    observed = Float64[]
    errors = Float64[]
    for a in eachindex(audit.profile_row)
        support = view(moments, 1, a, :)
        all(>=(0.0), support) && any(>(0.0), support) || error("Invalid or missing orbit support in PM aperture $(audit.profile_row[a])")
        push!(observed, audit.observed_r[a], audit.observed_t[a])
        push!(errors, audit.observed_r_err[a], audit.observed_t_err[a])
    end
    return PMFitData(moments, copy(audit.profile_row), observed, errors)
end

# Diagonal observational errors. Rows 2a-1 and 2a are radial and tangential.
# A line search can evaluate the exact nonlinear score with derivatives=false.
function _pm_chi2_state(data::PMFitData, w::AbstractVector{Float64}; derivatives::Bool=false)
    n = length(w)
    size(data.moments, 3) == n || error("PM moment/weight mismatch")
    all(x -> isfinite(x) && x >= 0.0, w) || throw(DomainError(:weights, "Invalid PM weights"))
    residuals = similar(data.observed)
    jacobian = derivatives ? Matrix{Float64}(undef, length(residuals), n) : nothing
    gradient = derivatives ? zeros(Float64, n) : nothing
    radial = tangential = 0.0
    totals = zeros(Float64, 6)
    for a in eachindex(data.aperture_ids)
        m = view(data.moments, :, a, :)
        fill!(totals, 0.0)
        @inbounds for j in 1:n, k in 1:6
            totals[k] += m[k,j] * w[j]
        end
        stats = _pm_centered_stats(totals)
        P = stats.support
        P > 0.0 || throw(DomainError(data.aperture_ids[a], "Zero weighted PM support"))
        for d in 1:2
            row = 2*a - 2 + d
            mu = d == 1 ? stats.mean_r : stats.mean_t
            sigma = d == 1 ? stats.sigma_r : stats.sigma_t
            err = data.errors[row]
            r = (sigma - data.observed[row]) / err
            residuals[row] = r
            if d == 1
                radial += r*r
            else
                tangential += r*r
            end
            derivatives || continue
            sigma > 0.0 || throw(DomainError(data.aperture_ids[a], "Undefined PM derivative at zero dispersion"))
            scale = inv(2.0 * sigma * P * err)
            @inbounds for j in 1:n
                dr = (m[d+3,j] - 2.0*mu*m[d+1,j] + (mu^2 - sigma^2)*m[1,j]) * scale
                jacobian[row,j] = dr
                gradient[j] += 2.0*r*dr
            end
        end
    end
    isfinite(radial + tangential) || error("Nonfinite PM score")
    derivatives && !(all(isfinite, jacobian) && all(isfinite, gradient)) && error("Nonfinite PM derivatives")
    return (chi2_pm_radial=radial, chi2_pm_tangential=tangential, chi2_pm_total=radial + tangential, residuals=residuals, jacobian=jacobian, gradient=gradient)
end
