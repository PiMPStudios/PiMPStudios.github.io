import bpy
m=bpy.data.materials.new('t'); m.use_nodes=True
nt=m.node_tree; n=nt.nodes.new('ShaderNodeMix'); n.data_type='RGBA'; n.blend_type='MULTIPLY'
print('INPUTS:')
for i,s in enumerate(n.inputs): print('  %d identifier=%-14s name=%-10s type=%-8s enabled=%s' % (i, s.identifier, s.name, s.type, s.enabled))
print('OUTPUTS:')
for i,s in enumerate(n.outputs): print('  %d identifier=%-14s name=%-10s type=%-8s enabled=%s' % (i, s.identifier, s.name, s.type, s.enabled))
