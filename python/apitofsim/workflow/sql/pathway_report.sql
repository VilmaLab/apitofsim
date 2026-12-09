create or replace view cluster_report as
select
    -- Cluster info (the main cluster)
    c.id as cluster_id,
    c.common_name as cluster_common_name,
    c.atomic_mass as cluster_atomic_mass,
    c.charge as cluster_charge,
    c.electronic_energy as cluster_electronic_energy,
    c.rotational_temperatures as cluster_rotational_temperatures,
    c.vibrational_temperatures as cluster_vibrational_temperatures,

    coalesce(parent_counts.pathways_as_parent, 0) as num_pathways_as_parent,
    coalesce(prod_counts.pathways_as_product, 0) as num_pathways_as_product,
    cn.structure_name as cluster_structure_name
from cluster c
left join cluster_constituent_names cn on cn.cluster_id = c.id
left join (
    select cluster_id, count(*) as pathways_as_parent
    from pathway
    group by cluster_id
) parent_counts on parent_counts.cluster_id = c.id
left join (
    select cluster_id, count(*) as pathways_as_product
    from (
        select id, product1_id as cluster_id from pathway where product1_id is not null
        union
        select id, product2_id as cluster_id from pathway where product2_id is not null
    ) t
    group by cluster_id
) prod_counts on prod_counts.cluster_id = c.id;

create or replace view pathway_report as
select
    -- Pathway info
    p.id as pathway_id,

    -- Cluster info (the main cluster)
    c.id as cluster_id,
    c.common_name as cluster_common_name,
    c.atomic_mass as cluster_atomic_mass,
    c.charge as cluster_charge,
    c.electronic_energy as cluster_electronic_energy,
    c.rotational_temperatures as cluster_rotational_temperatures,
    c.vibrational_temperatures as cluster_vibrational_temperatures,

    -- Product 1 info
    p1.id as product1_id,
    p1.common_name as product1_common_name,
    p1.atomic_mass as product1_atomic_mass,
    p1.charge as product1_charge,
    p1.electronic_energy as product1_electronic_energy,
    p1.rotational_temperatures as product1_rotational_temperatures,
    p1.vibrational_temperatures as product1_vibrational_temperatures,

    -- Product 2 info
    p2.id as product2_id,
    p2.common_name as product2_common_name,
    p2.atomic_mass as product2_atomic_mass,
    p2.charge as product2_charge,
    p2.electronic_energy as product2_electronic_energy,
    p2.rotational_temperatures as product2_rotational_temperatures,
    p2.vibrational_temperatures as product2_vibrational_temperatures,

    -- Energy
    product1_electronic_energy + product2_electronic_energy - cluster_electronic_energy as fragmentation_energy_hart,
    fragmentation_energy_hart * 3.157732e+5 as fragmentation_energy_kelvin,
    cn.structure_name as cluster_structure_name,
    p1n.structure_name as product1_structure_name,
    p2n.structure_name as product2_structure_name

from pathway p
inner join cluster c on c.id = p.cluster_id
inner join cluster p1 on p1.id = p.product1_id
inner join cluster p2 on p2.id = p.product2_id
left join cluster_constituent_names cn on cn.cluster_id = c.id
left join cluster_constituent_names p1n on p1n.cluster_id = p1.id
left join cluster_constituent_names p2n on p2n.cluster_id = p2.id;
