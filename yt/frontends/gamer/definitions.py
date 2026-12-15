geometry_parameters = {
    1: "cartesian",
    2: ("cylindrical", ("r", "theta", "z")),
    3: ("spherical", ("r", "theta", "phi")),
}

# names of the GAMER particle types, indexed by the value stored in "ParType"
particle_type_names = {
    0: "tracer",
    1: "generic",
    2: "dm",
    3: "star",
    4: "black_hole",
}

# lists of fields that are not
particle_field_exclusions = {
    "tracer": ["ParMass", "ParPot"]
}

