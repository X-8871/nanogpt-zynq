set candidate [file normalize [file join [file dirname [info script]] .. generated qkt8_pipe100_candidate system_synth.dcp]]
open_checkpoint $candidate

set cells [get_cells -hier -filter {NAME =~ *lm*}]
puts [format "LM_ROM_CHECK cells=%d" [llength $cells]]
foreach cell $cells {
    set ref [get_property REF_NAME $cell]
    set init [get_property INIT $cell]
    set name [get_property NAME $cell]
    if {[string match "LUT*" $ref]} {
        puts [format "LM_ROM_CELL %s REF=%s INIT=%s" $name $ref $init]
    }
}

close_design
exit
