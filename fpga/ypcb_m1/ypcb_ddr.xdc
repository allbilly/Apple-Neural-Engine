# YPCB-00338 / XC7K480T: board clock, LEDs and LiteDRAM MMCM placement.
set_property PACKAGE_PIN AA28 [get_ports SYS_CLK]
set_property IOSTANDARD LVCMOS18 [get_ports SYS_CLK]
create_clock -name sys_clk_50 -period 20.000 [get_ports SYS_CLK]

set_property PACKAGE_PIN P30 [get_ports {led[0]}]
set_property PACKAGE_PIN M30 [get_ports {led[1]}]
set_property PACKAGE_PIN N30 [get_ports {led[2]}]
set_property IOSTANDARD LVCMOS18 [get_ports {led[*]}]
set_false_path -to [get_ports {led[*]}]

# Same MMCM sites as the openTPU YPCB reference (otpu_top_ld.xdc): each
# channel's write-clock MMCM must sit in its DDR banks' clock regions.
set_property LOC MMCME2_ADV_X0Y2 [get_cells u_ld/ldmmcm0]
set_property LOC MMCME2_ADV_X0Y6 [get_cells u_ld/ldmmcm1]

set_property CFGBVS GND [current_design]
set_property CONFIG_VOLTAGE 1.8 [current_design]
