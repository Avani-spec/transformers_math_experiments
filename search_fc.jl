using Random
using LinearAlgebra
using Statistics
import StatsBase: countmap
using Dictionaries
using Printf
using Plots
using Combinatorics
using Dates

# Choose the problem to work on here!

#include("problem_triangle_free.jl")
include("problem_4_cycle_free.jl")
#include("problem_permanent_avoid_123.jl")

#########################################################################################

include("constants.jl")

BLAS.set_num_threads(1)

println("Using SINGLE THREAD mode")

#########################################################################################
# Utilities
#########################################################################################

function find_next_available_filename(base::String, extension::String)

    i = 1

    while true

        filename = @sprintf(
            "%s/%s_%d.%s",
            write_path,
            base,
            i,
            extension
        )

        if !isfile(filename)
            return filename
        end

        i += 1
    end
end

#########################################################################################
# Database structure
#########################################################################################

struct Database

    objects::Dictionary{OBJ_TYPE, REWARD_TYPE}

    rewards::Dictionary{REWARD_TYPE, Vector{OBJ_TYPE}}

    local_search_indices::Dictionary{REWARD_TYPE, UInt}
end

#########################################################################################

function new_db()

    return Database(
        Dictionary{OBJ_TYPE, REWARD_TYPE}(),
        Dictionary{REWARD_TYPE, Vector{OBJ_TYPE}}(),
        Dictionary{REWARD_TYPE, UInt}()
    )
end

#########################################################################################
# Initial objects
#########################################################################################

function initial_lines()

    input_file = ""

    for arg in ARGS

        if arg == "-i" || arg == "--input"

            input_file_index = findfirst(==(arg), ARGS) + 1

            if input_file_index <= length(ARGS)
                input_file = ARGS[input_file_index]
            end

            break
        end
    end

    println("Input file: ", input_file)

    lines = String[]

    if input_file != ""

        println("Using input file")

        open(input_file, "r") do file

            for line in eachline(file)

                if length(line) == length(empty_starting_point())
                    push!(lines, line)
                end
            end
        end

    else

        println("No input file provided")

        for _ in 1:num_initial_empty_objects
            push!(lines, empty_starting_point())
        end
    end

    return lines
end

#########################################################################################
# Reward
#########################################################################################

function reward(obj)

    return reward_calc(obj)
end

#########################################################################################

function reward(db, obj)

    if haskey(db.objects, obj)
        return db.objects[obj], false
    end

    return reward(obj), true
end

#########################################################################################
# Add objects to database
#########################################################################################

function add_db!(db, list_obj, list_rew=nothing)

    rewards_new_objects = []

    if list_rew != nothing

        for i in 1:length(list_obj)

            obj = list_obj[i]

            if !haskey(db.objects, obj)

                rew = list_rew[i]

                push!(rewards_new_objects, rew)

                set!(db.objects, obj, rew)

                if !haskey(db.rewards, rew)

                    insert!(db.rewards, rew, [obj])

                    insert!(db.local_search_indices, rew, 0)

                else

                    push!(db.rewards[rew], obj)
                end
            end
        end
    end

    return rewards_new_objects
end

#########################################################################################
# Shrink DB
#########################################################################################

function shrink!(db)

    count = 0

    rewards = [rew for rew in keys(db.rewards)]

    sort!(rewards, rev=true)

    for rew in rewards

        if count < target_db_size

            lg = length(db.rewards[rew])

            count += lg

            if count > target_db_size

                k = count - target_db_size

                for obj in db.rewards[rew][lg-k+1:end]

                    try
                        delete!(db.objects, obj)
                    catch e
                        println("delete error")
                    end
                end

                db.rewards[rew] =
                    db.rewards[rew][1:lg-k]

                db.local_search_indices[rew] =
                    min(db.local_search_indices[rew], lg-k)
            end

        else

            for obj in db.rewards[rew]
                unset!(db.objects, obj)
            end

            delete!(db.rewards, rew)

            delete!(db.local_search_indices, rew)
        end
    end

    return nothing
end

#########################################################################################

function print_db(db)

    rewards = [rew for rew in keys(db.rewards)]

    sort!(rewards, rev=true)

    db_size = 0

    for r in rewards
        db_size += length(db.rewards[r])
    end

    println("Database size = ", db_size)

    if db_size > 2 * target_db_size

        println("Shrinking database")

        shrink!(db)
    end
end

#########################################################################################
# Local Search
#########################################################################################

function local_search_on_object(db, obj)

    objects = String[]

    rewards = Float32[]

    greedily_expanded_objs =
        greedy_search_from_startpoint(db, obj)

    for greedily_expanded_obj in greedily_expanded_objs

        rew, new = reward(db, greedily_expanded_obj)

        if new

            push!(objects, greedily_expanded_obj)

            push!(rewards, rew)
        end
    end

    return objects, rewards
end

#########################################################################################

function local_search!(db, lines, start_ind, nb=nb_local_searches)

    all_objects = String[]

    all_rewards = Float32[]

    pool = String[]

    append!(
        pool,
        lines[start_ind:min(start_ind + nb - 1, length(lines))]
    )

    for obj in pool

        list_obj, list_rew =
            local_search_on_object(db, obj)

        append!(all_objects, list_obj)

        append!(all_rewards, list_rew)
    end

    add_db!(db, all_objects, all_rewards)

    return nothing
end

#########################################################################################
# Output
#########################################################################################

function write_output_to_file(db)

    rewards = [rew for rew in keys(db.rewards)]

    sort!(rewards, rev=true)

    if length(rewards) == 0

        println("Database empty")

        return
    end

    filename =
        find_next_available_filename(
            "search_output",
            "txt"
        )

    lines_written = 0

    open(filename, "w") do file

        for rew in rewards

            for obj in db.rewards[rew]

                write(file, obj * "\n")

                lines_written += 1

                if lines_written >= final_database_size
                    break
                end
            end

            if lines_written >= final_database_size
                break
            end
        end
    end

    println("Output written to ", filename)
end

#########################################################################################

function write_plot_to_file(db)

    rewards = [rew for rew in keys(db.rewards)]

    sort!(rewards, rev=true)

    if length(rewards) == 0
        return
    end

    reward_counts = [
        length(db.rewards[rew])
        for rew in rewards
    ]

    bar(
        rewards,
        reward_counts,
        xlabel="Scores",
        ylabel="Count",
        title="Score Distribution",
        legend=false
    )

    filename =
        find_next_available_filename(
            "plot",
            "png"
        )

    savefig(filename)

    println("Plot saved to ", filename)
end

#########################################################################################
# Main
#########################################################################################

function main()

    db = new_db()

    lines = initial_lines()

    println(length(lines))

    println(length(Set(lines)))

    start_idx = 1

    steps = 0

    while start_idx <= length(lines)

        println("Running local search step ", steps + 1)

        time_local_search = @elapsed begin

            local_search!(
                db,
                lines,
                start_idx
            )
        end

        start_idx += nb_local_searches

        steps += 1

        println(
            "Step completed in ",
            round(time_local_search, digits=2),
            " seconds"
        )

        print_db(db)
    end

    print_db(db)

    write_output_to_file(db)

    write_plot_to_file(db)
end

#########################################################################################
# Arguments
#########################################################################################

println(ARGS)

println(length(ARGS))

input_file =
    length(ARGS) >= 1 ? ARGS[1] : ""

nb_threads =
    length(ARGS) >= 2 ?
    parse(Int, ARGS[2]) : 1

num_initial_empty_objects =
    length(ARGS) >= 3 ?
    parse(Int, ARGS[3]) : 5

final_database_size =
    length(ARGS) >= 4 ?
    parse(Int, ARGS[4]) : 5

target_db_size =
    length(ARGS) >= 5 ?
    parse(Int, ARGS[5]) : 5

nb_local_searches =
    length(ARGS) >= 6 ?
    parse(Int, ARGS[6]) : 1

#########################################################################################

main()