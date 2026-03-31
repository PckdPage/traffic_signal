"""
Stage 3: Web-Based Traffic Management System
Flask Application - COMPLETE VERSION
"""

from flask import Flask, render_template, request, redirect, url_for, jsonify, send_file
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime
import os
import json
import subprocess
import pandas as pd
import plotly.graph_objects as go
from stable_baselines3 import DQN
import traci
import numpy as np

# Initialize Flask app
app = Flask(__name__)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///database.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['SECRET_KEY'] = 'getbetter'

# Initialize database
db = SQLAlchemy(app)

# Database Models
class Intersection(db.Model):
    """Store intersection configurations"""
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    intersection_type = db.Column(db.String(20), nullable=False)  # 2way, 3way, 4way
    
    # Turn restrictions (stored as JSON)
    north_straight = db.Column(db.Boolean, default=True)
    north_left = db.Column(db.Boolean, default=True)
    north_right = db.Column(db.Boolean, default=True)
    
    east_straight = db.Column(db.Boolean, default=True)
    east_left = db.Column(db.Boolean, default=True)
    east_right = db.Column(db.Boolean, default=True)
    
    south_straight = db.Column(db.Boolean, default=True)
    south_left = db.Column(db.Boolean, default=True)
    south_right = db.Column(db.Boolean, default=True)
    
    west_straight = db.Column(db.Boolean, default=True)
    west_left = db.Column(db.Boolean, default=True)
    west_right = db.Column(db.Boolean, default=True)
    
    traffic_mode = db.Column(db.String(20), default='normal')
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationship
    simulations = db.relationship('Simulation', backref='intersection', lazy=True)


class Simulation(db.Model):
    """Store simulation results"""
    id = db.Column(db.Integer, primary_key=True)
    intersection_id = db.Column(db.Integer, db.ForeignKey('intersection.id'), nullable=False)
    
    # Simulation parameters
    control_type = db.Column(db.String(20), nullable=False)  # 'baseline' or 'ai'
    duration = db.Column(db.Integer, default=1800)  # seconds
    
    # Results
    avg_waiting_time = db.Column(db.Float)
    max_queue_length = db.Column(db.Integer)
    total_throughput = db.Column(db.Integer)
    
    # Detailed data (stored as JSON)
    waiting_times = db.Column(db.Text)  # JSON array
    queue_lengths = db.Column(db.Text)  # JSON array
    
    completed_at = db.Column(db.DateTime, default=datetime.utcnow)


# Create database tables
with app.app_context():
    db.create_all()
    print("Database initialized!")


# ==================== ROUTES ====================

@app.route('/')
def index():
    """Home page - Dashboard"""
    intersections = Intersection.query.all()
    recent_sims = Simulation.query.order_by(Simulation.completed_at.desc()).limit(5).all()
    
    return render_template('index.html', 
                          intersections=intersections,
                          recent_simulations=recent_sims)


@app.route('/configure', methods=['GET', 'POST'])
def configure():
    """Configure new intersection"""
    if request.method == 'POST':
        # Get form data
        name = request.form.get('name')
        intersection_type = request.form.get('intersection_type')
        traffic_mode = request.form.get('traffic_mode', 'normal')
        
        # Get turn restrictions
        intersection = Intersection(
            name=name,
            intersection_type=intersection_type,
            traffic_mode=traffic_mode,
            
            # North
            north_straight=bool(request.form.get('north_straight')),
            north_left=bool(request.form.get('north_left')),
            north_right=bool(request.form.get('north_right')),
            
            # East
            east_straight=bool(request.form.get('east_straight')),
            east_left=bool(request.form.get('east_left')),
            east_right=bool(request.form.get('east_right')),
            
            # South
            south_straight=bool(request.form.get('south_straight')),
            south_left=bool(request.form.get('south_left')),
            south_right=bool(request.form.get('south_right')),
            
            # West
            west_straight=bool(request.form.get('west_straight')),
            west_left=bool(request.form.get('west_left')),
            west_right=bool(request.form.get('west_right')),
        )
        
        db.session.add(intersection)
        db.session.commit()
        
        return redirect(url_for('intersection_detail', id=intersection.id))
    
    return render_template('configure.html')


@app.route('/intersection/<int:id>')
def intersection_detail(id):
    """View intersection details"""
    intersection = Intersection.query.get_or_404(id)
    simulations = Simulation.query.filter_by(intersection_id=id).all()
    
    return render_template('intersection_detail.html',
                          intersection=intersection,
                          simulations=simulations)


@app.route('/simulate/<int:id>', methods=['POST'])
def simulate(id):
    """Run simulation for intersection"""
    intersection = Intersection.query.get_or_404(id)
    
    control_type = request.form.get('control_type', 'ai')  # 'baseline' or 'ai'
    duration = int(request.form.get('duration', 1800))
    
    # Run simulation
    try:
        results = run_simulation(intersection, control_type, duration)
        
        # Save to database
        simulation = Simulation(
            intersection_id=id,
            control_type=control_type,
            duration=duration,
            avg_waiting_time=results['avg_waiting'],
            max_queue_length=results['max_queue'],
            total_throughput=results['throughput'],
            waiting_times=json.dumps(results['waiting_times']),
            queue_lengths=json.dumps(results['queue_lengths'])
        )
        
        db.session.add(simulation)
        db.session.commit()
        
        return redirect(url_for('results', sim_id=simulation.id))
    
    except Exception as e:
        return f"Error running simulation: {str(e)}", 500


@app.route('/results/<int:sim_id>')
def results(sim_id):
    """Display simulation results"""
    simulation = Simulation.query.get_or_404(sim_id)
    intersection = simulation.intersection
    
    # Parse JSON data
    waiting_times = json.loads(simulation.waiting_times)
    queue_lengths = json.loads(simulation.queue_lengths)
    
    # Create charts
    waiting_chart = create_waiting_time_chart(waiting_times)
    queue_chart = create_queue_chart(queue_lengths)
    
    return render_template('results.html',
                          simulation=simulation,
                          intersection=intersection,
                          waiting_chart=waiting_chart,
                          queue_chart=queue_chart)


@app.route('/compare/<int:id>')
def compare(id):
    """Compare baseline vs AI for an intersection"""
    intersection = Intersection.query.get_or_404(id)
    
    # Get latest baseline and AI simulations
    baseline = Simulation.query.filter_by(
        intersection_id=id, 
        control_type='baseline'
    ).order_by(Simulation.completed_at.desc()).first()
    
    ai = Simulation.query.filter_by(
        intersection_id=id, 
        control_type='ai'
    ).order_by(Simulation.completed_at.desc()).first()
    
    if not baseline or not ai:
        return "Need both baseline and AI simulations to compare", 400
    
    # Calculate improvements (with zero-division protection)
    improvements = {
        'waiting_time': 0,
        'queue_length': 0,
        'throughput': 0
    }
    
    # Waiting time improvement
    if baseline.avg_waiting_time > 0:
        improvements['waiting_time'] = ((baseline.avg_waiting_time - ai.avg_waiting_time) / baseline.avg_waiting_time * 100)
    
    # Queue length improvement
    if baseline.max_queue_length > 0:
        improvements['queue_length'] = ((baseline.max_queue_length - ai.max_queue_length) / baseline.max_queue_length * 100)
    
    # Throughput improvement
    if baseline.total_throughput > 0:
        improvements['throughput'] = ((ai.total_throughput - baseline.total_throughput) / baseline.total_throughput * 100)
    elif ai.total_throughput > 0:
        improvements['throughput'] = 100  # AI got some through, baseline got 0
    
    # Create comparison chart
    comparison_chart = create_comparison_chart(baseline, ai)
    
    return render_template('compare.html',
                          intersection=intersection,
                          baseline=baseline,
                          ai=ai,
                          improvements=improvements,
                          comparison_chart=comparison_chart)


@app.route('/export/<int:sim_id>')
def export_csv(sim_id):
    """Export simulation results as CSV"""
    simulation = Simulation.query.get_or_404(sim_id)
    
    # Create DataFrame
    waiting_times = json.loads(simulation.waiting_times)
    queue_lengths = json.loads(simulation.queue_lengths)
    
    df = pd.DataFrame({
        'Time_Step': range(len(waiting_times)),
        'Waiting_Time': waiting_times,
        'Queue_Length': queue_lengths
    })
    
    # Save to CSV
    os.makedirs('data/exports', exist_ok=True)
    filename = f"simulation_{sim_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    filepath = os.path.join('data', 'exports', filename)
    
    df.to_csv(filepath, index=False)
    
    return send_file(filepath, as_attachment=True)


@app.route('/delete/<int:id>', methods=['POST'])
def delete_intersection(id):
    """Delete intersection and all its simulations"""
    intersection = Intersection.query.get_or_404(id)
    
    # Delete associated simulations
    Simulation.query.filter_by(intersection_id=id).delete()
    
    # Delete intersection
    db.session.delete(intersection)
    db.session.commit()
    
    return redirect(url_for('index'))


# ==================== HELPER FUNCTIONS ====================

def get_valid_phases(intersection_type):
    """Get valid traffic light phases from the running SUMO simulation.

    Matches the exact logic used in the training scripts (train_3way.py, train_4way.py)
    to ensure the AI model's action space aligns with the phase mapping.
    """
    # Number of actions must match what the model was trained with
    if intersection_type == '2way':
        n_actions = 2
    elif intersection_type == '3way':
        n_actions = 3
    else:  # 4way
        n_actions = 4

    tls_id = traci.trafficlight.getIDList()[0]
    logic = traci.trafficlight.getAllProgramLogics(tls_id)[0]
    green_phases = [i for i in range(len(logic.phases))
                    if 'G' in logic.phases[i].state or 'g' in logic.phases[i].state]

    if len(green_phases) >= n_actions:
        return green_phases[:n_actions]
    else:
        return list(range(min(n_actions, len(logic.phases))))


def generate_custom_route_file(intersection, traffic_mode):
    """Generate a SUMO route file that respects the intersection's turn restrictions.

    Maps each restriction checkbox to the corresponding SUMO route, using
    Nepal left-hand traffic conventions (facing south from north: left=east, right=west).
    """
    probabilities = {
        'normal': {'car': 0.075, 'motorcycle': 0.0525, 'bus': 0.015, 'truck': 0.0075},
        'medium': {'car': 0.15, 'motorcycle': 0.105, 'bus': 0.03, 'truck': 0.015},
        'heavy': {'car': 0.2, 'motorcycle': 0.14, 'bus': 0.04, 'truck': 0.02},
    }
    probs = probabilities.get(traffic_mode, probabilities['normal'])

    # (route_id, from_edge, to_edge, restriction_attribute)
    route_restriction_map = {
        '4way': [
            ('route_n_s', 'north_in', 'south_out', 'north_straight'),
            ('route_n_e', 'north_in', 'east_out', 'north_left'),
            ('route_n_w', 'north_in', 'west_out', 'north_right'),
            ('route_e_w', 'east_in', 'west_out', 'east_straight'),
            ('route_e_s', 'east_in', 'south_out', 'east_left'),
            ('route_e_n', 'east_in', 'north_out', 'east_right'),
            ('route_s_n', 'south_in', 'north_out', 'south_straight'),
            ('route_s_w', 'south_in', 'west_out', 'south_left'),
            ('route_s_e', 'south_in', 'east_out', 'south_right'),
            ('route_w_e', 'west_in', 'east_out', 'west_straight'),
            ('route_w_n', 'west_in', 'north_out', 'west_left'),
            ('route_w_s', 'west_in', 'south_out', 'west_right'),
        ],
        '3way': [
            ('route_n_e', 'north_in', 'east_out', 'north_left'),
            ('route_n_w', 'north_in', 'west_out', 'north_right'),
            ('route_e_n', 'east_in', 'north_out', 'east_right'),
            ('route_e_w', 'east_in', 'west_out', 'east_straight'),
            ('route_w_n', 'west_in', 'north_out', 'west_left'),
            ('route_w_e', 'west_in', 'east_out', 'west_straight'),
        ],
        '2way': [
            ('route_n_e', 'north_in', 'east_out', 'north_straight'),
            ('route_e_n', 'east_in', 'north_out', 'east_straight'),
        ],
    }

    itype = intersection.intersection_type
    all_routes = route_restriction_map.get(itype, [])

    allowed = [(rid, fin, fout) for rid, fin, fout, attr in all_routes
               if getattr(intersection, attr, True)]

    if not allowed:
        raise ValueError("No routes allowed — at least one turn movement must be enabled")

    lines = [
        "<?xml version='1.0' encoding='UTF-8'?>",
        '<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
        'xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/routes_file.xsd">',
        '    <vType id="car" length="4.5" maxSpeed="13.88888888888889" accel="2.6" decel="4.5" sigma="0.5" />',
        '    <vType id="motorcycle" length="2.0" maxSpeed="16.666666666666668" accel="3.0" decel="5.0" sigma="0.5" />',
        '    <vType id="bus" length="12.0" maxSpeed="11.11111111111111" accel="1.2" decel="4.0" sigma="0.5" />',
        '    <vType id="truck" length="10.0" maxSpeed="9.722222222222221" accel="1.0" decel="4.0" sigma="0.5" />',
    ]

    for rid, fin, fout in allowed:
        lines.append(f'    <route id="{rid}" edges="{fin} {fout}" />')

    flow_id = 0
    for rid, _, _ in allowed:
        for vtype in ['car', 'motorcycle', 'bus', 'truck']:
            lines.append(
                f'    <flow id="flow_{flow_id}" type="{vtype}" route="{rid}" '
                f'begin="0" end="3600" probability="{probs[vtype]}" '
                f'departLane="best" departSpeed="max" />'
            )
            flow_id += 1

    lines.append('</routes>')

    os.makedirs('sumo/routes', exist_ok=True)
    route_path = f"sumo/routes/{itype}_custom_{intersection.id}.rou.xml"
    with open(route_path, 'w', encoding='UTF-8') as f:
        f.write('\n'.join(lines) + '\n')

    return route_path


def run_simulation(intersection, control_type, duration):
    """Run SUMO simulation with baseline or AI control"""

    traffic_mode = intersection.traffic_mode or 'normal'

    # Generate custom route file that respects turn restrictions
    custom_route_file = generate_custom_route_file(intersection, traffic_mode)

    # Create SUMO config pointing to the custom route file
    network_file = f"sumo/networks/{intersection.intersection_type}.net.xml"
    if not os.path.exists(network_file):
        raise FileNotFoundError(f"SUMO network not found: {network_file}")

    network_rel = os.path.relpath(network_file, 'sumo/configs')
    route_rel = os.path.relpath(custom_route_file, 'sumo/configs')

    sumo_config = f"sumo/configs/{intersection.intersection_type}_custom.sumocfg"
    config_content = f"""<?xml version="1.0" encoding="UTF-8"?>
<configuration xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/sumoConfiguration.xsd">
    <input>
        <net-file value="{network_rel}"/>
        <route-files value="{route_rel}"/>
    </input>
    <time>
        <begin value="0"/>
        <end value="{duration}"/>
    </time>
</configuration>"""

    with open(sumo_config, 'w') as f:
        f.write(config_content)

    # Close any existing TraCI connection before starting a new one
    try:
        if traci.isLoaded():
            traci.close()
    except Exception:
        pass

    # Start SUMO simulation
    sumo_cmd = ['sumo-gui', '-c', sumo_config, '--start', '--no-warnings']
    traci.start(sumo_cmd)

    # Get edges for this intersection type
    edges = get_edges_for_type(intersection.intersection_type)

    # Get valid phases (must be after traci.start, queries TLS program)
    valid_phases = get_valid_phases(intersection.intersection_type)

    # Initialize data collection
    waiting_times = []
    queue_lengths = []
    throughput = 0

    try:
        if control_type == 'baseline':
            # Fixed-time control
            phase_duration = 30  # 30 seconds per phase
            current_phase_idx = 0
            phase_timer = 0

            for step in range(duration):
                phase_timer += 1
                if phase_timer >= phase_duration:
                    current_phase_idx = (current_phase_idx + 1) % len(valid_phases)
                    phase_timer = 0
                    try:
                        tls_id = traci.trafficlight.getIDList()[0]
                        traci.trafficlight.setPhase(tls_id, valid_phases[current_phase_idx])
                    except:
                        pass

                traci.simulationStep()

                # Collect metrics
                metrics = get_metrics(edges)
                waiting_times.append(metrics['avg_waiting'])
                queue_lengths.append(metrics['queue_length'])
                throughput = metrics['throughput']

        else:
            # AI (DQN) control
            # Model selection: generic (no restrictions) → adaptive → scenario → generic
            model_path = get_ai_model_path(intersection)
            model = DQN.load(model_path)

            # Adaptive model needs restriction flags in the state vector
            use_adaptive_state = 'adaptive' in os.path.basename(model_path)
            print(f"AI Control | model: {os.path.basename(model_path)} | "
                  f"adaptive_state: {use_adaptive_state} | phases: {valid_phases}")

            # Match training: enforce minimum green duration before phase switch
            min_green_duration = 10
            current_phase      = valid_phases[0]
            time_since_change  = 0
            tls_id = traci.trafficlight.getIDList()[0]

            for step in range(duration):
                # Build state — adaptive model needs restriction flags appended
                if use_adaptive_state:
                    state = get_adaptive_state(edges, intersection)
                else:
                    state = get_state(edges, intersection.intersection_type)

                # AI decides action
                action, _ = model.predict(state, deterministic=True)
                target_phase = valid_phases[int(action) % len(valid_phases)]

                # Only switch phase after min_green_duration (matches training env)
                if target_phase != current_phase and time_since_change >= min_green_duration:
                    try:
                        traci.trafficlight.setPhase(tls_id, target_phase)
                    except Exception:
                        pass
                    current_phase     = target_phase
                    time_since_change = 0

                time_since_change += 1

                # Step simulation
                traci.simulationStep()

                # Collect metrics
                metrics = get_metrics(edges)
                waiting_times.append(metrics['avg_waiting'])
                queue_lengths.append(metrics['queue_length'])
                throughput = metrics['throughput']

    finally:
        # Close SUMO
        traci.close()

    # Return results
    return {
        'avg_waiting': sum(waiting_times) / len(waiting_times) if waiting_times else 0,
        'max_queue': max(queue_lengths) if queue_lengths else 0,
        'throughput': throughput,
        'waiting_times': waiting_times,
        'queue_lengths': queue_lengths
    }


def detect_restriction_scenario(intersection):
    """Return a matching restriction scenario name or None.

    Looks up the intersection's turn-restriction flags against any
    scenario-specific models that exist on disk under
    data/models/restrictions/{type}/.  Returns the scenario name if
    a trained model file is found whose name encodes the same flags.

    Returns None if no matching scenario model exists (the caller falls
    back to the adaptive or generic model).
    """
    itype = intersection.intersection_type
    models_dir = os.path.join('data', 'models', 'restrictions', itype)
    if not os.path.isdir(models_dir):
        return None

    # Build a flag-string key from the intersection's boolean fields so we
    # can match it against model filenames (e.g. dqn_3way_no_north_left_normal.zip)
    if itype == '3way':
        flag_fields = ['north_left', 'north_right',
                       'east_straight', 'east_right',
                       'west_left', 'west_straight']
    elif itype == '4way':
        flag_fields = ['north_straight', 'north_left', 'north_right',
                       'east_straight',  'east_left',  'east_right',
                       'south_straight', 'south_left', 'south_right',
                       'west_straight',  'west_left',  'west_right']
    else:
        return None

    blocked = [f for f in flag_fields if not getattr(intersection, f, True)]
    if not blocked:
        return None   # no restrictions — caller uses generic model

    # Try to find a model whose filename contains all blocked flags
    try:
        for fname in os.listdir(models_dir):
            if not fname.endswith('.zip'):
                continue
            if all(flag in fname for flag in blocked):
                # Return the stem without leading "dqn_{type}_" and trailing "_normal"
                stem = fname[:-4]  # strip .zip
                return stem
    except Exception:
        pass

    return None


def has_any_restriction(intersection) -> bool:
    """Return True if any physically possible turn movement is blocked.

    For 3-way the only possible routes are:
        north_left, north_right, east_straight, east_right, west_left, west_straight
    For 4-way all 12 turn flags are physically possible.
    """
    itype = intersection.intersection_type
    if itype == '2way':
        route_flags = ['north_straight', 'east_straight']
    elif itype == '3way':
        route_flags = ['north_left', 'north_right',
                       'east_straight', 'east_right',
                       'west_left', 'west_straight']
    else:  # 4way
        route_flags = ['north_straight', 'north_left', 'north_right',
                       'east_straight',  'east_left',  'east_right',
                       'south_straight', 'south_left', 'south_right',
                       'west_straight',  'west_left',  'west_right']
    return not all(getattr(intersection, f, True) for f in route_flags)


def get_ai_model_path(intersection):
    """Return the best available DQN model path for this intersection.

    Selection order:
        1. No restrictions at all         → generic model  (dqn_{type}_normal)
        2. Any restriction + adaptive exists → adaptive model (dqn_{type}_adaptive)
        3. Any restriction + scenario match  → scenario-specific model
        4. Fallback                          → generic model
    """
    itype = intersection.intersection_type

    # ── No restrictions → use the generic model ───────────────────────────
    if not has_any_restriction(intersection):
        return f"data/models/dqn_{itype}"

    # ── Restrictions present → prefer adaptive model ──────────────────────
    adaptive_path = f"data/models/adaptive/dqn_{itype}_adaptive"
    if os.path.exists(adaptive_path + ".zip"):
        print(f"Using adaptive model: {adaptive_path}")
        return adaptive_path

    # ── Fall back to scenario-specific model if one matches ───────────────
    scenario_stem = detect_restriction_scenario(intersection)
    if scenario_stem:
        restriction_path = f"data/models/restrictions/{itype}/{scenario_stem}"
        if os.path.exists(restriction_path + ".zip"):
            print(f"Using restriction-specific model: {restriction_path}")
            return restriction_path

    # ── Final fallback: generic model ─────────────────────────────────────
    print(f"Warning: no restriction model found — using generic model")
    return f"data/models/dqn_{itype}"


def get_edges_for_type(intersection_type):
    """Get edge IDs based on intersection type"""
    if intersection_type == '2way':
        return ['north_in', 'east_in']
    elif intersection_type == '3way':
        return ['north_in', 'east_in', 'west_in']
    else:  # 4way
        return ['north_in', 'east_in', 'south_in', 'west_in']


def get_adaptive_state(edges, intersection):
    """Build the state vector for the adaptive model.

    Appends restriction flags (0.0/1.0) to the traffic metrics so the model
    knows which movements are currently blocked.  Uses /100 normalisation for
    waiting time to match the adaptive training environment.

    Shape: (15,) for 3-way  |  (20,) for 4-way
    """
    try:
        from src.stage2.restrictions.adaptive.adaptive_environment import (
            encode_restriction_flags,
            FLAGS_ORDER_3WAY,
            FLAGS_ORDER_4WAY,
        )
        itype       = intersection.intersection_type
        flags_order = FLAGS_ORDER_3WAY if itype == '3way' else FLAGS_ORDER_4WAY
        restrictions = {f: getattr(intersection, f, True) for f in flags_order}
        restriction_flags = encode_restriction_flags(restrictions, itype)
    except Exception:
        n_flags = 9 if intersection.intersection_type == '3way' else 12
        restriction_flags = np.ones(n_flags, dtype=np.float32)

    state = []
    for edge_id in edges:
        try:
            vehicles  = traci.edge.getLastStepVehicleIDs(edge_id)
            density   = min(len(vehicles) / 20, 1.0)
            avg_wait  = (np.mean([traci.vehicle.getWaitingTime(v) for v in vehicles])
                         if vehicles else 0.0)
            wait_norm = min(avg_wait / 100.0, 1.0)   # adaptive env uses /100
        except Exception:
            density, wait_norm = 0.0, 0.0
        state.extend([density, wait_norm])

    state.extend(restriction_flags.tolist())
    return np.array(state, dtype=np.float32)


def get_state(edges, intersection_type):
    """Get current traffic state"""
    state = []
    for edge_id in edges:
        try:
            vehicles = traci.edge.getLastStepVehicleIDs(edge_id)
            density = min(len(vehicles) / 20, 1.0)
            
            if vehicles:
                avg_wait = np.mean([traci.vehicle.getWaitingTime(v) for v in vehicles])
                wait_norm = min(avg_wait / 60, 1.0)
            else:
                wait_norm = 0.0
            
            state.extend([density, wait_norm])
        except:
            state.extend([0.0, 0.0])
    
    return np.array(state, dtype=np.float32)


def get_metrics(edges):
    """Get current traffic metrics"""
    total_waiting = 0
    total_queue = 0
    total_vehicles = 0
    vehicles_passed = 0
    
    for edge_id in edges:
        try:
            vehicles = traci.edge.getLastStepVehicleIDs(edge_id)
            total_vehicles += len(vehicles)
            
            for veh_id in vehicles:
                total_waiting += traci.vehicle.getWaitingTime(veh_id)
                if traci.vehicle.getSpeed(veh_id) < 0.1:
                    total_queue += 1
        except:
            pass
    
    try:
        vehicles_passed = traci.simulation.getArrivedNumber()
    except:
        pass
    
    return {
        'avg_waiting': total_waiting / max(total_vehicles, 1),
        'queue_length': total_queue,
        'throughput': vehicles_passed
    }


def create_waiting_time_chart(waiting_times):
    """Create waiting time chart using Plotly"""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        y=waiting_times,
        mode='lines',
        name='Waiting Time',
        line=dict(color='#3b82f6', width=2)
    ))
    
    fig.update_layout(
        title='Average Waiting Time Over Time',
        xaxis_title='Time Step',
        yaxis_title='Waiting Time (seconds)',
        template='plotly_white',
        height=400
    )
    
    return fig.to_html(full_html=False)


def create_queue_chart(queue_lengths):
    """Create queue length chart"""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        y=queue_lengths,
        mode='lines',
        name='Queue Length',
        line=dict(color='#ef4444', width=2),
        fill='tozeroy'
    ))
    
    fig.update_layout(
        title='Queue Length Over Time',
        xaxis_title='Time Step',
        yaxis_title='Number of Vehicles',
        template='plotly_white',
        height=400
    )
    
    return fig.to_html(full_html=False)


def create_comparison_chart(baseline, ai):
    """Create comparison bar chart"""
    fig = go.Figure(data=[
        go.Bar(name='Baseline', x=['Avg Waiting', 'Max Queue', 'Throughput'],
               y=[baseline.avg_waiting_time, baseline.max_queue_length, baseline.total_throughput],
               marker_color='#ef4444'),
        go.Bar(name='AI (DQN)', x=['Avg Waiting', 'Max Queue', 'Throughput'],
               y=[ai.avg_waiting_time, ai.max_queue_length, ai.total_throughput],
               marker_color='#10b981')
    ])
    
    fig.update_layout(
        title='Baseline vs AI Performance',
        barmode='group',
        template='plotly_white',
        height=400
    )
    
    return fig.to_html(full_html=False)

if __name__ == '__main__':

    print("Open browser: http://localhost:5000")

    app.run(debug=True, port=5000)