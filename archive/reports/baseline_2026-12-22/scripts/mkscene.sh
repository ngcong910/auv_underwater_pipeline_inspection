S=$1; K=$2; name=$3; rpy=$4
{ cat <<'X'
<?xml version="1.0"?>
<scenario>
 <environment><ned latitude="41.7777" longitude="3.0333"/>
  <ocean><water density="1031.0" jerlov="0.1"/><waves height="0.0"/><particles enabled="false"/><current type="uniform"><velocity xyz="0.0 0.0 0.0"/></current></ocean>
  <atmosphere><sun azimuth="35.0" elevation="40.0"/></atmosphere></environment>
 <include file="$(find mola_auv_sim)/scenarios/materials_looks.scn"/>
 <include file="$(find mola_auv_sim)/scenarios/inspection_looks.scn"/>
X
sed "s|<world_transform rpy=\"[^\"]*\" xyz=\"[^\"]*\"/>|<world_transform rpy=\"$rpy\" xyz=\"0.0 0.0 20.0\"/>|" $K/scenarios/mola_auv_inspection_white.scn | grep -v '<?xml\|^ *<scenario>\|^ *</scenario>'
echo "</scenario>"; } > $S/probe/scene_$name.scn
