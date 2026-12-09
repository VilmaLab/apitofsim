create or replace view cluster_structure_names as
with parts as (
    select s.cluster_id, s.basis, entry.ordinality,
        part.formula, part.count as copies, part.charge
    from cluster_structure s,
        unnest(json_transform(s.constituents, '[{"formula":"VARCHAR","count":"INTEGER","charge":"BIGINT"}]'))
        with ordinality as entry(part, ordinality)
), formulas as (
    select *,
        translate(formula, '0123456789', '₀₁₂₃₄₅₆₇₈₉') ||
        case when charge = 0 then '' else
            case when abs(charge) = 1 then '' else
                translate(abs(charge)::varchar, '0123456789', '⁰¹²³⁴⁵⁶⁷⁸⁹') end ||
            case when charge > 0 then '⁺' else '⁻' end
        end as charged_formula
    from parts
), terms as (
    select cluster_id, basis, ordinality,
        case when copies = 1 then charged_formula else
            case
                when charge = 0 and regexp_full_match(formula, '[A-Z][a-z]?') then charged_formula
                when contains(formula, '(') then '[' || charged_formula || ']'
                else '(' || charged_formula || ')'
            end || translate(copies::varchar, '0123456789', '₀₁₂₃₄₅₆₇₈₉')
        end as term
    from formulas
)
select cluster_id, basis, string_agg(term, '·' order by ordinality) as structure_name
from terms group by cluster_id, basis;

create or replace view cluster_constituent_names as
select cluster_id, structure_name from cluster_structure_names where basis = 'constituents';
