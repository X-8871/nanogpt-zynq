set PL_BASE 0x40000000
set LN_F_BASE 0x10120000
set WEIGHTS_BASE 0x11A20000
set LM_SCALE_BASE 0x13205000
set ARGMAX_BASE 0x10140000
set VOCAB_SIZE 65
set D_MODEL 384

proc r32 {addr} {
    return [expr {[mrd -force -value $addr] & 0xffffffff}]
}

proc w32 {addr value} {
    mwr -force $addr $value
}

proc signed8 {value} {
    if {$value >= 128} { return [expr {$value - 256}] }
    return $value
}

proc signed32 {value} {
    set value [expr {$value & 0xffffffff}]
    if {$value >= 0x80000000} { return [expr {$value - 0x100000000}] }
    return $value
}

array set word_cache {}

proc read_s8_cached {addr} {
    global word_cache
    set word_addr [expr {$addr & 0xfffffffc}]
    if {![info exists word_cache($word_addr)]} {
        set word_cache($word_addr) [r32 $word_addr]
    }
    set shift [expr {($addr & 3) * 8}]
    return [signed8 [expr {($word_cache($word_addr) >> $shift) & 0xff}]]
}

proc clamp8_tcl {value} {
    if {$value > 127} { return 127 }
    if {$value < -128} { return -128 }
    return $value
}

proc argmax_with_mean {mean} {
    global LN_F_BASE WEIGHTS_BASE LM_SCALE_BASE VOCAB_SIZE D_MODEL
    set best_score [expr {-(1 << 62)}]
    set best_token 0
    for {set vocab 0} {$vocab < $VOCAB_SIZE} {incr vocab} {
        set acc 0
        set scale [r32 [expr {$LM_SCALE_BASE + ($vocab * 4)}]]
        for {set dim 0} {$dim < $D_MODEL} {incr dim} {
            set x [clamp8_tcl [expr {[read_s8_cached [expr {$LN_F_BASE + $dim}]] - $mean}]]
            set w [read_s8_cached [expr {$WEIGHTS_BASE + ($dim * $VOCAB_SIZE) + $vocab}]]
            set acc [expr {$acc + ($x * $w)}]
        }
        set score [expr {$acc * $scale}]
        if {$vocab == 0 || $score > $best_score} {
            set best_score $score
            set best_token $vocab
        }
    }
    return $best_token
}

proc run_pl_lm_head {mode} {
    global PL_BASE LN_F_BASE WEIGHTS_BASE LM_SCALE_BASE ARGMAX_BASE
    w32 [expr {$PL_BASE + 0x00}] 0x00000002
    after 10
    w32 [expr {$PL_BASE + 0x30}] $mode
    w32 [expr {$PL_BASE + 0x40}] $LN_F_BASE
    w32 [expr {$PL_BASE + 0x44}] $ARGMAX_BASE
    w32 [expr {$PL_BASE + 0x48}] $WEIGHTS_BASE
    w32 [expr {$PL_BASE + 0x4c}] $LM_SCALE_BASE
    w32 [expr {$PL_BASE + 0x50}] 0
    w32 [expr {$PL_BASE + 0x64}] $ARGMAX_BASE
    w32 [expr {$PL_BASE + 0x80}] 1
    w32 [expr {$PL_BASE + 0x84}] 0
    w32 [expr {$PL_BASE + 0x00}] 0x00000001
    set status 0
    for {set i 0} {$i < 10000} {incr i} {
        set status [r32 [expr {$PL_BASE + 0x04}]]
        if {($status & 0x1) != 0 || ($status & 0x4) != 0} { break }
        after 10
    }
    return $status
}

connect
targets -set -filter {name =~ "*Cortex-A9*#0"}
catch {stop}

set status [run_pl_lm_head 0x00000400]
set pl_word [r32 $ARGMAX_BASE]
set pl_token [expr {$pl_word & 0x7f}]
set fast_debug [r32 [expr {$PL_BASE + 0x5c}]]

set slow_status [run_pl_lm_head 0x00000080]
set slow_word [r32 $ARGMAX_BASE]
set slow_token [expr {$slow_word & 0x7f}]

set scores {}
set trunc_scores {}
for {set vocab 0} {$vocab < $VOCAB_SIZE} {incr vocab} {
    set acc 0
    set scale [r32 [expr {$LM_SCALE_BASE + ($vocab * 4)}]]
    for {set dim 0} {$dim < $D_MODEL} {incr dim} {
        set x [read_s8_cached [expr {$LN_F_BASE + $dim}]]
        set w [read_s8_cached [expr {$WEIGHTS_BASE + ($dim * $VOCAB_SIZE) + $vocab}]]
        set acc [expr {$acc + ($x * $w)}]
    }
    lappend scores [list [expr {$acc * $scale}] $vocab $acc $scale]
    lappend trunc_scores [list [signed32 [expr {$acc * $scale}]] $vocab]
}

set sorted [lsort -integer -decreasing -index 0 $scores]
set trunc_sorted [lsort -integer -decreasing -index 0 $trunc_scores]
set ps_token [lindex [lindex $sorted 0] 1]
set trunc_token [lindex [lindex $trunc_sorted 0] 1]
set lnf_sum 0
for {set dim 0} {$dim < $D_MODEL} {incr dim} {
    set lnf_sum [expr {$lnf_sum + [read_s8_cached [expr {$LN_F_BASE + $dim}]]}]
}
set lnf_mean [expr {$lnf_sum / $D_MODEL}]
set slow_ps_token [argmax_with_mean $lnf_mean]
set top {}
for {set i 0} {$i < 5} {incr i} {
    lappend top [lindex $sorted $i]
}

puts [format "LM_COMPARE status=0x%08x pl_token=%d ps_token=%d mailbox_token=%d" \
    $status $pl_token [expr {$ps_token}] [expr {[r32 0x00020400] & 0x7f}]]
puts [format "LM_COMPARE_SLOW status=0x%08x pl_token=%d ps_token_mean=%d row_mean=%d" \
    $slow_status $slow_token $slow_ps_token $lnf_mean]
puts [format "LM_COMPARE_FAST_ROM low32=0x%08x expected=0x35f705f7" $fast_debug]
puts [format "LM_COMPARE_REG full_status=0x%08x stage=0x%08x quality_base=0x%08x ddr_errors=%d first_addr=0x%08x first_info=0x%08x" \
    [r32 [expr {$PL_BASE + 0x54}]] [r32 [expr {$PL_BASE + 0x58}]] \
    [r32 [expr {$PL_BASE + 0x64}]] [r32 [expr {$PL_BASE + 0x88}]] \
    [r32 [expr {$PL_BASE + 0x8c}]] [r32 [expr {$PL_BASE + 0x90}]]]
puts [format "LM_COMPARE_OUT raw_10140000=0x%08x raw_12f00000=0x%08x" \
    [r32 0x10140000] [r32 0x12f00000]]
puts [format "LM_COMPARE_CFG mode=0x%08x input=0x%08x output=0x%08x weights=0x%08x scales=0x%08x active=%d row_start=%d" \
    [r32 [expr {$PL_BASE + 0x30}]] [r32 [expr {$PL_BASE + 0x40}]] \
    [r32 [expr {$PL_BASE + 0x44}]] [r32 [expr {$PL_BASE + 0x48}]] \
    [r32 [expr {$PL_BASE + 0x4c}]] [r32 [expr {$PL_BASE + 0x80}]] \
    [r32 [expr {$PL_BASE + 0x84}]]]
puts [format "LM_COMPARE_TOP score_vocab_acc_scale=%s" $top]
puts [format "LM_COMPARE_TRUNC32 token=%d top=%s" $trunc_token [lrange $trunc_sorted 0 4]]
puts [format "LM_COMPARE_LNF first_bytes=%d,%d,%d,%d,%d,%d,%d,%d" \
    [read_s8_cached $LN_F_BASE] [read_s8_cached [expr {$LN_F_BASE + 1}]] \
    [read_s8_cached [expr {$LN_F_BASE + 2}]] [read_s8_cached [expr {$LN_F_BASE + 3}]] \
    [read_s8_cached [expr {$LN_F_BASE + 4}]] [read_s8_cached [expr {$LN_F_BASE + 5}]] \
    [read_s8_cached [expr {$LN_F_BASE + 6}]] [read_s8_cached [expr {$LN_F_BASE + 7}]]]
for {set mean -128} {$mean <= 127} {incr mean} {
    set adjusted_token [argmax_with_mean $mean]
    if {$adjusted_token == 0} {
        puts [format "LM_COMPARE_ROW_MEAN candidate=%d adjusted_token=0" $mean]
    }
}

disconnect
exit 0
