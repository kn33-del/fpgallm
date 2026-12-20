# Put the compute units in SLR1; T4 (u_mem) stays next to HBM in SLR0.
set pb [get_pblocks -quiet -filter {NAME =~ *dynamic*SLR1*}]
if {[llength $pb] != 1} { puts "FLOORPLAN: pblocks found: [get_pblocks]"; error "no unique SLR1 dynamic pblock" }
set top [get_cells -hier -filter {NAME =~ */llm_kernel_1/inst/u_top}]
foreach m {u_mm u_attn u_mlp u_mm_arb u_ctrl} {
  set c [get_cells -quiet $top/$m]
  if {[llength $c]} { add_cells_to_pblock $pb $c; puts "FLOORPLAN: $m -> $pb" }
}
