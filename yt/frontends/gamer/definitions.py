geometry_parameters = {
    1: "cartesian",
    2: ("cylindrical", ("r", "theta", "z")),
    3: ("spherical", ("r", "theta", "phi")),
}

# EoS lookup dictionary
eos_types = {
    1: "gamma",
    2: "isothermal",
    3: "nuclear",
    4: "tabular",
    5: "cosmic_ray",
    6: "taub-mathews"
    7: "user",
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

