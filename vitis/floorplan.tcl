# Floorplan for llm_kernel on the U55C. Sourced right before place_design (see vitis/vivado.cfg).
# Based on Siyuan's fix ("U55C build fix: placing compute in SLR1", Dec 18).
#
# Why: failed builds put almost everything in SLR0 (next to HBM): SLR0 87.8% of CLB sites,
# SLR1 31.9%, SLR2 12.6%, and routing failed with [Route 35-3] congestion level 7.
# hmss_0 (HBM subsystem, ~111k LUTs) must stay in SLR0, so our compute moves out.
#
# What: T1 (u_mm), T2 (u_attn), T3 (u_mlp), the mm arbiter and the sequencer go to SLR1.
# T4 (u_mem), u_regs and u_b_slice's memory side stay in SLR0. The 8192-bit weight bus
# crosses through rd_slice (llm_top.sv), so that crossing is register to register.
#
# Check during the build:
#   grep FLOORPLAN build/vpp/link/vivado/vpl/prj/prj.runs/impl_1/runme.log   (expect 5 lines)

set pb [get_pblocks -quiet -filter {NAME =~ *dynamic*SLR1*}]
if {[llength $pb] != 1} {
  puts "FLOORPLAN: pblocks found: [get_pblocks]"
  error "FLOORPLAN: no unique SLR1 dynamic pblock"
}
set top [get_cells -hier -filter {NAME =~ */llm_kernel_1/inst/u_top}]
if {[llength $top] != 1} { error "FLOORPLAN: llm_kernel_1/inst/u_top not found" }

set n 0
foreach m {u_mm u_attn u_mlp u_mm_arb u_ctrl} {
  set c [get_cells -quiet $top/$m]
  if {[llength $c]} {
    add_cells_to_pblock $pb $c
    puts "FLOORPLAN: $m -> $pb"
    incr n
  } else {
    puts "FLOORPLAN: WARNING $m not found (renamed?), left unplaced"
  }
}
puts "FLOORPLAN: moved $n of 5 modules to SLR1"
