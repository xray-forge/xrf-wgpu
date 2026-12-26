struct NagaConstants {
    int first_vertex;
    int first_instance;
    uint other;
};
ConstantBuffer<NagaConstants> _NagaConstants: register(b0, space1);

struct Input {
    uint vertex_index : SV_VertexID;
    uint instance_index : SV_InstanceID;
};

struct VertexInput_copy_struct_members {
    uint instance_index_2 : SV_InstanceID;
    uint vertex_index_1 : SV_VertexID;
    int first_vertex : SV_StartVertexLocation;
    uint first_instance : SV_StartInstanceLocation;
};

struct VertexInput_pass_struct_to_function {
    uint instance_index_3 : SV_InstanceID;
    uint vertex_index_2 : SV_VertexID;
    int first_vertex_1 : SV_StartVertexLocation;
    uint first_instance_1 : SV_StartInstanceLocation;
};

struct VertexInput_copy_parameters {
    uint instance_index_4 : SV_InstanceID;
    uint vertex_index_3 : SV_VertexID;
    int first_vertex_2 : SV_StartVertexLocation;
    uint first_instance_2 : SV_StartInstanceLocation;
};

struct VertexInput_read_instance_alone {
    uint instance_index_5 : SV_InstanceID;
    uint first_instance_3 : SV_StartInstanceLocation;
};

uint sum_indices(Input in_2)
{
    return (in_2.vertex_index + in_2.instance_index);
}

float4 copy_struct_members(VertexInput_copy_struct_members vertexinput_copy_struct_members) : SV_Position
{
    Input in_ = { (vertexinput_copy_struct_members.first_vertex + vertexinput_copy_struct_members.vertex_index_1), (vertexinput_copy_struct_members.first_instance + vertexinput_copy_struct_members.instance_index_2) };
    uint vertex = in_.vertex_index;
    uint vertex_again = in_.vertex_index;
    uint instance = in_.instance_index;
    uint instance_again = in_.instance_index;
    return float4(float(vertex), float(instance), float(vertex_again), float(instance_again));
}

float4 pass_struct_to_function(VertexInput_pass_struct_to_function vertexinput_pass_struct_to_function) : SV_Position
{
    Input in_1 = { (vertexinput_pass_struct_to_function.first_vertex_1 + vertexinput_pass_struct_to_function.vertex_index_2), (vertexinput_pass_struct_to_function.first_instance_1 + vertexinput_pass_struct_to_function.instance_index_3) };
    const uint _e1 = sum_indices(in_1);
    const uint _e3 = sum_indices(in_1);
    return float4(float(_e1), float(_e3), 0.0, 1.0);
}

float4 copy_parameters(VertexInput_copy_parameters vertexinput_copy_parameters) : SV_Position
{
    uint vertex_index = (vertexinput_copy_parameters.first_vertex_2 + vertexinput_copy_parameters.vertex_index_3);
    uint instance_index = (vertexinput_copy_parameters.first_instance_2 + vertexinput_copy_parameters.instance_index_4);
    return float4(float(vertex_index), float(instance_index), float(vertex_index), float(instance_index));
}

float4 read_instance_alone(VertexInput_read_instance_alone vertexinput_read_instance_alone) : SV_Position
{
    uint instance_index_1 = (vertexinput_read_instance_alone.first_instance_3 + vertexinput_read_instance_alone.instance_index_5);
    return (float(instance_index_1)).xxxx;
}

[numthreads(1, 1, 1)]
void count_workgroups(uint3 groups : SV_GroupID)
{
    uint count = ((uint3(_NagaConstants.first_vertex, _NagaConstants.first_instance, _NagaConstants.other).x * uint3(_NagaConstants.first_vertex, _NagaConstants.first_instance, _NagaConstants.other).y) * uint3(_NagaConstants.first_vertex, _NagaConstants.first_instance, _NagaConstants.other).z);
    return;
}
