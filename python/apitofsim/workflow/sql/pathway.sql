create sequence cluster_id_sequence start 1;
create sequence pathway_id_sequence start 1;

create table cluster (
    id integer default nextval('cluster_id_sequence') primary key,
    common_name varchar,
    atomic_mass double,
    charge int,
    electronic_energy double,
    rotational_temperatures double[3],
    vibrational_temperatures double[],
    import_info json
);

create table pathway (
    id integer default nextval('pathway_id_sequence') primary key,
    cluster_id integer not null,
    product1_id integer not null,
    product2_id integer not null,
    foreign key (cluster_id) references cluster (id),
    foreign key (product1_id) references cluster (id),
    foreign key (product2_id) references cluster (id)
);

create table cluster_annotation (
    cluster_id integer primary key,
    constituents json not null,
    variant json not null,
    foreign key (cluster_id) references cluster (id)
);

create table cluster_structure (
    cluster_id integer not null,
    basis varchar not null check (basis in ('constituents', 'geometry')),
    graph varchar not null,
    constituents json not null,
    provenance json not null,
    ase_id integer,
    atom_map integer[],
    primary key (cluster_id, basis),
    check ((ase_id is null) = (atom_map is null)),
    foreign key (cluster_id) references cluster (id)
);
