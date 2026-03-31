import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from typing import Dict, List, Tuple

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config_loader import ConfigLoader

class SUMOEnvironmentSetup:
    """Create and manage SUMO simulation environment for Nepal traffic"""
    
    def __init__(self, sumo_dir: str = "sumo"):
        self.sumo_dir = sumo_dir
        self.networks_dir = os.path.join(sumo_dir, "networks")
        self.routes_dir = os.path.join(sumo_dir, "routes")
        self.configs_dir = os.path.join(sumo_dir, "configs")
        self.loader = ConfigLoader()
        
        # Create directories
        os.makedirs(self.networks_dir, exist_ok=True)
        os.makedirs(self.routes_dir, exist_ok=True)
        os.makedirs(self.configs_dir, exist_ok=True)
        
    def create_network(self, intersection_type: str) -> str:
        """Create SUMO network file for intersection
        
        Args:
            intersection_type: '2way', '3way', or '4way'
            
        Returns:
            Path to generated network file
        """
        print(f"🚦 CREATING SUMO NETWORK: {intersection_type.upper()}")
        
        network_file = os.path.join(self.networks_dir, f"{intersection_type}.net.xml")
        
        # Create network based on type
        if intersection_type == "4way":
            self._create_4way_network(network_file)
        elif intersection_type == "3way":
            self._create_3way_network(network_file)
        elif intersection_type == "2way":
            self._create_2way_network(network_file)
        else:
            raise ValueError(f"Unknown intersection type: {intersection_type}")
        
        print(f"Network created: {network_file}")
        return network_file
    
    def _create_4way_network(self, output_file: str):
        """Create 4-way intersection network with LEFT-LANE driving for Nepal"""
        # Create nodes file
        nodes_content = """<?xml version="1.0" encoding="UTF-8"?>
<nodes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/nodes_file.xsd">
    <node id="center" type="traffic_light" x="0.0" y="0.0"/>
    <node id="north" type="priority" x="0.0" y="200.0"/>
    <node id="east" type="priority" x="200.0" y="0.0"/>
    <node id="south" type="priority" x="0.0" y="-200.0"/>
    <node id="west" type="priority" x="-200.0" y="0.0"/>
</nodes>"""
        
        nodes_file = output_file.replace('.net.xml', '.nod.xml')
        with open(nodes_file, 'w') as f:
            f.write(nodes_content)
        
        # Create edges file - 100m length for better throughput
        edges_content = """<?xml version="1.0" encoding="UTF-8"?>
<edges xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/edges_file.xsd">
    <!-- Incoming edges -->
    <edge id="north_in" from="north" to="center" numLanes="3" speed="13.89" length="100"/>
    <edge id="east_in" from="east" to="center" numLanes="3" speed="13.89" length="100"/>
    <edge id="south_in" from="south" to="center" numLanes="3" speed="13.89" length="100"/>
    <edge id="west_in" from="west" to="center" numLanes="3" speed="13.89" length="100"/>
    
    <!-- Outgoing edges -->
    <edge id="north_out" from="center" to="north" numLanes="3" speed="13.89" length="100"/>
    <edge id="east_out" from="center" to="east" numLanes="3" speed="13.89" length="100"/>
    <edge id="south_out" from="center" to="south" numLanes="3" speed="13.89" length="100"/>
    <edge id="west_out" from="center" to="west" numLanes="3" speed="13.89" length="100"/>
</edges>"""
        
        edges_file = output_file.replace('.net.xml', '.edg.xml')
        with open(edges_file, 'w') as f:
            f.write(edges_content)
        
        # Generate network using netconvert
        cmd = [
            'netconvert',
            '--node-files', nodes_file,
            '--edge-files', edges_file,
            '--output-file', output_file,
            '--lefthand',  # LEFT-LANE DRIVING FOR NEPAL
            '--no-turnarounds',
            '--junctions.corner-detail', '5',
            '--tls.default-type', 'static'
        ]
        
        try:
            subprocess.run(cmd, check=True, capture_output=True)
        except subprocess.CalledProcessError as e:
            print(f"Error creating network: {e}")
            print(f"Output: {e.output}")
            raise
    
    def _create_3way_network(self, output_file: str):
        """Create 3-way intersection network (Y-junction)"""
        nodes_content = """<?xml version="1.0" encoding="UTF-8"?>
<nodes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/nodes_file.xsd">
    <node id="center" type="traffic_light" x="0.0" y="0.0"/>
    <node id="north" type="priority" x="0.0" y="200.0"/>
    <node id="east" type="priority" x="200.0" y="0.0"/>
    <node id="west" type="priority" x="-200.0" y="0.0"/>
</nodes>"""
        
        nodes_file = output_file.replace('.net.xml', '.nod.xml')
        with open(nodes_file, 'w') as f:
            f.write(nodes_content)
        
        edges_content = """<?xml version="1.0" encoding="UTF-8"?>
<edges xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/edges_file.xsd">
    <edge id="north_in" from="north" to="center" numLanes="3" speed="13.89" length="100"/>
    <edge id="east_in" from="east" to="center" numLanes="2" speed="13.89" length="100"/>
    <edge id="west_in" from="west" to="center" numLanes="2" speed="13.89" length="100"/>
    
    <edge id="north_out" from="center" to="north" numLanes="3" speed="13.89" length="100"/>
    <edge id="east_out" from="center" to="east" numLanes="2" speed="13.89" length="100"/>
    <edge id="west_out" from="center" to="west" numLanes="2" speed="13.89" length="100"/>
</edges>"""
        
        edges_file = output_file.replace('.net.xml', '.edg.xml')
        with open(edges_file, 'w') as f:
            f.write(edges_content)
        
        cmd = [
            'netconvert',
            '--node-files', nodes_file,
            '--edge-files', edges_file,
            '--output-file', output_file,
            '--lefthand',
            '--no-turnarounds'
        ]
        
        try:
            subprocess.run(cmd, check=True, capture_output=True)
        except subprocess.CalledProcessError as e:
            print(f"❌ Error creating network: {e}")
            raise
    
    def _create_2way_network(self, output_file: str):
        """Create 2-way intersection network (T-junction)"""
        nodes_content = """<?xml version="1.0" encoding="UTF-8"?>
<nodes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/nodes_file.xsd">
    <node id="center" type="traffic_light" x="0.0" y="0.0"/>
    <node id="north" type="priority" x="0.0" y="200.0"/>
    <node id="east" type="priority" x="200.0" y="0.0"/>
</nodes>"""
        
        nodes_file = output_file.replace('.net.xml', '.nod.xml')
        with open(nodes_file, 'w') as f:
            f.write(nodes_content)
        
        edges_content = """<?xml version="1.0" encoding="UTF-8"?>
<edges xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/edges_file.xsd">
    <edge id="north_in" from="north" to="center" numLanes="2" speed="13.89" length="100"/>
    <edge id="east_in" from="east" to="center" numLanes="2" speed="13.89" length="100"/>
    
    <edge id="north_out" from="center" to="north" numLanes="2" speed="13.89" length="100"/>
    <edge id="east_out" from="center" to="east" numLanes="2" speed="13.89" length="100"/>
</edges>"""
        
        edges_file = output_file.replace('.net.xml', '.edg.xml')
        with open(edges_file, 'w') as f:
            f.write(edges_content)
        
        cmd = [
            'netconvert',
            '--node-files', nodes_file,
            '--edge-files', edges_file,
            '--output-file', output_file,
            '--lefthand',
            '--no-turnarounds'
        ]
        
        try:
            subprocess.run(cmd, check=True, capture_output=True)
        except subprocess.CalledProcessError as e:
            print(f"Error creating network: {e}")
            raise
    
    def create_routes(self, intersection_type: str, traffic_mode: str = "heavy") -> str:
        """Create route file with EXPLICIT routes including internal edges
        
        Args:
            intersection_type: '2way', '3way', or '4way'
            traffic_mode: 'normal', 'medium', or 'heavy'
            
        Returns:
            Path to route file
        """
        print(f"🚗 CREATING ROUTES: {intersection_type.upper()} - {traffic_mode.upper()}")
        
        route_file = os.path.join(self.routes_dir, f"{intersection_type}_{traffic_mode}.rou.xml")
        
        # Get traffic parameters
        traffic_config = self.loader.load_traffic_config()
        mode_params = traffic_config['traffic_modes'][traffic_mode]
        vehicle_types = traffic_config['vehicle_types']
        
        # Create route XML
        root = ET.Element('routes')
        root.set('xmlns:xsi', 'http://www.w3.org/2001/XMLSchema-instance')
        root.set('xsi:noNamespaceSchemaLocation', 'http://sumo.dlr.de/xsd/routes_file.xsd')
        
        # Add vehicle type definitions
        for vtype_name, vtype_params in vehicle_types.items():
            vtype = ET.SubElement(root, 'vType')
            vtype.set('id', vtype_name)
            vtype.set('length', str(vtype_params['length']))
            max_speed_ms = vtype_params['max_speed'] / 3.6
            vtype.set('maxSpeed', str(max_speed_ms))
            
            # Add realistic driving parameters
            if vtype_name == 'car':
                vtype.set('accel', '2.6')
                vtype.set('decel', '4.5')
                vtype.set('sigma', '0.5')
            elif vtype_name == 'motorcycle':
                vtype.set('accel', '3.0')
                vtype.set('decel', '5.0')
                vtype.set('sigma', '0.5')
            elif vtype_name == 'bus':
                vtype.set('accel', '1.2')
                vtype.set('decel', '4.0')
                vtype.set('sigma', '0.5')
            elif vtype_name == 'truck':
                vtype.set('accel', '1.0')
                vtype.set('decel', '4.0')
                vtype.set('sigma', '0.5')
        
        # Define EXPLICIT routes with internal edges
        routes_def = self._get_route_definitions(intersection_type)
        
        for route_id, edges in routes_def.items():
            route = ET.SubElement(root, 'route')
            route.set('id', route_id)
            route.set('edges', ' '.join(edges))
        
        # Create flows
        flow_id = 0
        flow_prob = mode_params['flow_probability']
        
        for route_id in routes_def.keys():
            for vtype_name, vtype_params in vehicle_types.items():
                flow = ET.SubElement(root, 'flow')
                flow.set('id', f'flow_{flow_id}')
                flow.set('type', vtype_name)
                flow.set('route', route_id)
                flow.set('begin', '0')
                flow.set('end', '3600')
                
                probability = vtype_params['probability'] * flow_prob
                flow.set('probability', str(probability))
                flow.set('departLane', 'best')
                flow.set('departSpeed', 'max')
                
                flow_id += 1
        
        # Write to file
        tree = ET.ElementTree(root)
        ET.indent(tree, space='    ')
        tree.write(route_file, encoding='UTF-8', xml_declaration=True)
        
        print(f"Routes created: {route_file}")
        print(f"   Total flows: {flow_id}")
        
        return route_file
    
    def _get_route_definitions(self, intersection_type: str) -> Dict[str, List[str]]:
        """Get route definitions WITH internal edges for proper navigation
        
        Internal edges follow pattern :center_X_Y
        These MUST match your actual network file!
        """
        
        if intersection_type == "4way":
            # 4-WAY has 12 routes (4 directions × 3 destinations each)
            return {
                # North to destinations (straight=S, left=E, right=W in left-hand traffic)
                'route_n_s': ['north_in', ':center_7_0', 'south_out'],
                'route_n_e': ['north_in', ':center_8_0', 'east_out'],
                'route_n_w': ['north_in', ':center_11_0', 'west_out'],
                # East to destinations (straight=W, left=S, right=N in left-hand traffic)
                'route_e_w': ['east_in', ':center_4_0', 'west_out'],
                'route_e_s': ['east_in', ':center_3_0', 'south_out'],
                'route_e_n': ['east_in', ':center_3_0', 'north_out'],
                # South to destinations (straight=N, left=W, right=E in left-hand traffic)
                'route_s_n': ['south_in', ':center_13_0', 'north_out'],
                'route_s_w': ['south_in', ':center_12_0', 'west_out'],
                'route_s_e': ['south_in', ':center_16_0', 'east_out'],
                # West to destinations (straight=E, left=N, right=S in left-hand traffic)
                'route_w_e': ['west_in', ':center_6_0', 'east_out'],
                'route_w_n': ['west_in', ':center_5_0', 'north_out'],
                'route_w_s': ['west_in', ':center_9_0', 'south_out'],
            }
        elif intersection_type == "3way":
            # 3-WAY has 6 routes (North, East, West only - NO South)
            return {
                'route_n_e': ['north_in', ':center_1_0', 'east_out'],
                'route_n_w': ['north_in', ':center_2_0', 'west_out'],
                'route_e_n': ['east_in', ':center_3_0', 'north_out'],
                'route_e_w': ['east_in', ':center_4_0', 'west_out'],
                'route_w_n': ['west_in', ':center_5_0', 'north_out'],
                'route_w_e': ['west_in', ':center_6_0', 'east_out']
            }
        elif intersection_type == "2way":
            # 2-WAY has 2 routes (North and East only)
            return {
                'route_n_e': ['north_in', ':center_1_0', 'east_out'],
                'route_e_n': ['east_in', ':center_2_0', 'north_out']
            }
        else:
            raise ValueError(f"Unknown intersection type: {intersection_type}")
    
    def create_sumo_config(self, intersection_type: str, traffic_mode: str = "heavy") -> str:
        """Create SUMO configuration file"""
        config_file = os.path.join(self.configs_dir, f"{intersection_type}.sumocfg")
        network_file = os.path.join(self.networks_dir, f"{intersection_type}.net.xml")
        route_file = os.path.join(self.routes_dir, f"{intersection_type}_{traffic_mode}.rou.xml")
        
        network_rel = os.path.relpath(network_file, self.configs_dir)
        route_rel = os.path.relpath(route_file, self.configs_dir)
        
        config_content = f"""<?xml version="1.0" encoding="UTF-8"?>
<configuration xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/sumoConfiguration.xsd">
    <input>
        <net-file value="{network_rel}"/>
        <route-files value="{route_rel}"/>
    </input>
    <time>
        <begin value="0"/>
        <end value="3600"/>
    </time>
</configuration>"""
        
        with open(config_file, 'w') as f:
            f.write(config_content)
        
        print(f"Config created: {config_file}")
        return config_file
    
    def setup_complete_environment(self, intersection_type: str = "4way", traffic_mode: str = "heavy") -> Dict[str, str]:
        """Setup complete SUMO environment"""
        print(f"\nSETUP: {intersection_type.upper()} - {traffic_mode.upper()}")
        
        network_file = self.create_network(intersection_type)
        route_files = {}
        for mode in ['normal', 'medium', 'heavy']:
            route_files[mode] = self.create_routes(intersection_type, mode)
        
        config_file = self.create_sumo_config(intersection_type, traffic_mode)
        
        print(f"{intersection_type.upper()} environment complete!\n")
        
        return {
            'network': network_file,
            'routes': route_files,
            'config': config_file
        }


def main():
    """Setup SUMO environment for all intersection types"""
    setup = SUMOEnvironmentSetup()
    

    
    for int_type in ["2way", "3way", "4way"]:
        setup.setup_complete_environment(int_type, "normal")

if __name__ == "__main__":
    main()